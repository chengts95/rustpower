//! Canonical baseline extractor compiling an initialized `World` (`PowerFlowMat` + `NodeAggRes`)
//! into an immutable [`ExtractedGridBundle`].
//!
//! Design invariants:
//! - Single source of truth: runs `PFPrepare` (`prepare_solver_inputs`) if registered so pending
//!   topology/switch/`ParamDiff` updates are flushed into `PowerFlowMat` + `NodeAggRes` **without**
//!   running an unconstrained AC solve on the source `World`.
//! - Extracts 1-port GSU / POI-RVC stars directly from `PowerFlowMat.y_bus` (`y_ss = 0` with
//!   `Y_host` as the exact principal submatrix on host buses), inheriting all switch models
//!   (`SwitchPluginTypeA`, `SwitchPluginTypeB`, `LineSwitchPlugin`, `TransformerSwitchPlugin`),
//!   phase-shifting transformers, off-nominal taps, and shunts with zero redundant re-assembly.
//! - Zero `HashMap`, zero `HashSet`, zero `CooMatrix`.

use bevy_ecs::prelude::*;
use bevy_ecs::schedule::Schedules;
use nalgebra_sparse::CscMatrix;
use num_complex::Complex64;

use crate::{
    basic::{
        ecs::{
            elements::*,
            powerflow::{
                prepare::{PFPrepare, prepare_solver_inputs},
                structure_update::FullRebuildEvent,
                systems::PowerFlowMat,
            },
        },
        jacobian_cache::{JacobianCache, mirror_positions},
        solver::{DefaultSolver, Solve},
    },
    qlim::model::{
        BusQLimits, LocalPvSpec, PreparedRemoteGroup, PreparedRemoteMember, RemoteVoltageGroup,
        RemoteVoltageGroups,
    },
};

use super::{
    contract::{HostEntityCatalog, HostGrid},
    host::{KronHost, KronHostBuilder},
    plugins::{
        MeshedPvPlugin, MeshedPvSpec, MeshedPvState, PoiRvcStarPlugin, PoiRvcStarSpec,
        PoiRvcStarState, PoiRvcUnitSpec, QlimControlConfig, RemoteRvcPlugin, RemoteRvcSpec,
        RemoteRvcState, TerminalPlantPlugin, TerminalUnitSpec, TerminalUnitState,
    },
};

const MIN_COUPLING_NORM_SQR: f64 = 1e-24;

#[derive(Clone, Copy)]
struct LeafCoupling {
    nbr: usize,
    y_gg: Complex64,
    y_gs: Complex64,
    y_sg: Complex64,
}

/// Immutable host + archetype bundle extracted from `PowerFlowMat`.
///
/// Cloneable and `Send + Sync` so [`super::study::PreparedAugmented`] can share one snapshot across
/// multiple `Global` / `Schur` / CPF studies without re-extracting `Y_bus`.
#[derive(Clone)]
pub struct ExtractedGridBundle {
    pub grid: HostGrid,
    pub catalog: HostEntityCatalog,
    pub terminal_units: Vec<TerminalUnitSpec>,
    pub poi_rvc_stars: Vec<PoiRvcStarSpec>,
    pub meshed_pvs: Vec<MeshedPvSpec>,
    pub remote_rvcs: Vec<RemoteRvcSpec>,
    pub total_rvc_groups: usize,
    /// Present when `SwitchPluginTypeA` merged ideal closed bus-bus switches (`orig -> merged`).
    pub original_to_merged: Option<Vec<usize>>,
    /// Source generator `Entity -> merged_bus` lookup for `Entity`-oriented RVC specifications.
    pub gen_entities: Vec<(Entity, usize)>,
}

/// Ensure `PowerFlowMat` reflects all pending topology and parameter messages without running
/// an unconstrained power flow on `world`.
pub fn ensure_prepared_powerflow_mat(world: &mut World) -> Result<(), String> {
    let has_pf_prepare = world
        .get_resource::<Schedules>()
        .is_some_and(|s| s.contains(PFPrepare));
    if has_pf_prepare {
        if !world.contains_resource::<PowerFlowMat>()
            && world.contains_resource::<Messages<FullRebuildEvent>>()
        {
            world.write_message(FullRebuildEvent);
        }
        prepare_solver_inputs(world);
    }
    if !world.contains_resource::<PowerFlowMat>() {
        return Err("initialize the power-flow model before preparing augmented study".into());
    }
    Ok(())
}

impl ExtractedGridBundle {
    /// Extract an immutable bundle from `world` (flushing pending `PFPrepare` diffs first).
    pub fn from_world(
        world: &mut World,
        remote_groups_override: Option<&[RemoteVoltageGroup]>,
        v_init_override: Option<&[Complex64]>,
        enable_plant_condensation: bool,
    ) -> Result<Self, String> {
        ensure_prepared_powerflow_mat(world)?;

        let sbase = world
            .get_resource::<PFCommonData>()
            .ok_or("augmented solver requires PFCommonData in source World")?
            .sbase;
        let inv_s_base = 1.0 / sbase;

        let original_to_merged = world
            .get_resource::<NodeAggRes>()
            .map(|a| a.original_to_merged.clone());
        let merged_index = |i: usize| original_to_merged.as_ref().map_or(i, |map| map[i]);

        let n_bus = world.resource::<PowerFlowMat>().v_bus_init.len();
        if n_bus == 0 {
            return Err("empty network (0 buses)".into());
        }

        let rvc_owned: Vec<RemoteVoltageGroup> = match remote_groups_override {
            Some(slice) => slice.to_vec(),
            None => world
                .get_resource::<RemoteVoltageGroups>()
                .map(|r| r.0.clone())
                .unwrap_or_default(),
        };

        // 1. Collect source Bus & Generator entities and aggregate generator Q-limits per merged node.
        let mut bus_entities = vec![None; n_bus];
        {
            let mut q = world.query::<(Entity, &BusMatrixIndex, Option<&OutOfService>)>();
            for (entity, idx, oos) in q.iter(world) {
                if oos.is_some() {
                    continue;
                }
                let m = merged_index(idx.0);
                if m < n_bus && bus_entities[m].is_none() {
                    bus_entities[m] = Some(entity);
                }
            }
        }

        let mut bus_q_limits: Vec<Option<BusQLimits>> = vec![None; n_bus];
        let mut gen_v_set: Vec<Option<f64>> = vec![None; n_bus];
        let mut gen_entities: Vec<(Entity, usize)> = Vec::new();
        {
            let mut q_gen = world.query_filtered::<(
                Entity,
                &TargetBusMatrixIndex,
                &TargetVmPu,
                Option<&PQLim>,
            ), (With<TargetPMW>, Without<OutOfService>)>();
            for (entity, bus, vm, lim) in q_gen.iter(world) {
                let m = merged_index(bus.0);
                if m >= n_bus {
                    continue;
                }
                gen_entities.push((entity, m));
                gen_v_set[m] = Some(vm.0);
                let (min_mvar, max_mvar) =
                    lim.map_or((f64::NEG_INFINITY, f64::INFINITY), |l| (l.q.min, l.q.max));
                let entry = bus_q_limits[m].get_or_insert(BusQLimits {
                    min_pu: 0.0,
                    max_pu: 0.0,
                });
                entry.min_pu += min_mvar * inv_s_base;
                entry.max_pu += max_mvar * inv_s_base;
            }
        }

        // 2. Read canonical injections, partition roles, initial voltages, and degree-1 leaves
        //    directly from `PowerFlowMat` (single source of truth for all switch & tap models).
        let mat = world.resource::<PowerFlowMat>();
        let n_active_full = mat.npq + mat.npv;
        if n_active_full >= n_bus || (mat.npv + 2 * mat.npq) == 0 {
            return Err("invalid bus partition: missing slack bus or empty active set".into());
        }

        let mut p_spec_full = vec![0.0; n_bus];
        let mut q_fixed_full = vec![0.0; n_bus];
        let mut v_init_full = vec![Complex64::new(1.0, 0.0); n_bus];
        let mut pv_v_set = vec![1.0; n_bus];
        let mut is_pv_base = vec![false; n_bus];
        let mut is_slack = vec![false; n_bus];

        for m_perm in 0..n_bus {
            let b = mat.from_perm[m_perm];
            p_spec_full[b] = mat.s_bus[m_perm].re;
            q_fixed_full[b] = mat.s_bus[m_perm].im;
            let v0 = mat.v_bus_init[m_perm];
            v_init_full[b] = v0;
            if m_perm >= mat.npq && m_perm < n_active_full {
                is_pv_base[b] = true;
                pv_v_set[b] = gen_v_set[b].unwrap_or_else(|| v0.norm());
            } else if m_perm >= n_active_full {
                is_slack[b] = true;
            }
        }

        if let Some(v_ov) = v_init_override {
            apply_warm_start_override(
                v_ov,
                original_to_merged.as_deref(),
                &mut pv_v_set,
                &mut v_init_full,
            )?;
        }

        let full_mirror = mirror_positions(&mat.y_bus);
        let (y_diag_full, leaf_coupling) = detect_degree1_leaves(mat, &full_mirror);

        // 3. Validate RVC groups (using flat boolean flags, zero HashSet).
        let mut rvc_groups = rvc_owned;
        let mut rvc_target_flag = vec![false; n_bus];
        let mut rvc_member_flag = vec![false; n_bus];
        for (g_idx, grp) in rvc_groups.iter_mut().enumerate() {
            if grp.members.is_empty() {
                return Err(format!("remote voltage group {g_idx} has no members"));
            }
            if !grp.v_set_pu.is_finite() || grp.v_set_pu <= 0.0 {
                return Err(format!("remote voltage group {g_idx} has invalid v_set_pu"));
            }
            if grp.target_bus_index >= original_to_merged.as_ref().map_or(n_bus, Vec::len) {
                return Err(format!(
                    "remote voltage group {g_idx} has out-of-bounds target bus {}",
                    grp.target_bus_index
                ));
            }
            let target = merged_index(grp.target_bus_index);
            grp.target_bus_index = target;
            if target >= n_bus || is_slack[target] {
                return Err(format!(
                    "remote voltage group {g_idx} has invalid or slack target bus {target}"
                ));
            }
            if rvc_target_flag[target] {
                return Err(format!(
                    "conflicting remote voltage groups targeting bus {target}"
                ));
            }
            rvc_target_flag[target] = true;

            let alpha_sum: f64 = grp.members.iter().map(|m| m.alpha).sum();
            if !alpha_sum.is_finite() || alpha_sum <= 0.0 {
                return Err(format!("remote voltage group {g_idx} invalid alpha sum"));
            }
            let raw_limit = original_to_merged.as_ref().map_or(n_bus, Vec::len);
            for m in &mut grp.members {
                if !m.alpha.is_finite() || m.alpha <= 0.0 || m.q_min_pu > m.q_max_pu {
                    return Err(format!("remote voltage group {g_idx} invalid member spec"));
                }
                if m.bus_index >= raw_limit {
                    return Err(format!(
                        "remote voltage group {g_idx} has out-of-bounds member bus {}",
                        m.bus_index
                    ));
                }
                let mb = merged_index(m.bus_index);
                m.bus_index = mb;
                if mb >= n_bus || is_slack[mb] {
                    return Err(format!(
                        "remote voltage group {g_idx} invalid or slack member bus {mb}"
                    ));
                }
                if rvc_member_flag[mb] {
                    return Err(format!(
                        "generator bus {mb} in multiple remote voltage groups"
                    ));
                }
                rvc_member_flag[mb] = true;
            }
        }
        for grp in &rvc_groups {
            let t = grp.target_bus_index;
            if is_pv_base[t] && !rvc_member_flag[t] {
                return Err(format!(
                    "remote voltage target bus {t} conflicts with local PV bus"
                ));
            }
        }

        // 4. Partition 1-port archetypes (`PoiRvcStarSpec`, `TerminalUnitSpec`) with `y_ss = 0`.
        let mut is_plant_internal = vec![false; n_bus];
        let mut poi_rvc_v_set: Vec<Option<f64>> = vec![None; n_bus];
        let mut poi_rvc_stars: Vec<PoiRvcStarSpec> = Vec::new();
        let mut terminal_units: Vec<TerminalUnitSpec> = Vec::new();
        let mut global_rvc_indices: Vec<usize> = Vec::new();

        for (g_idx, grp) in rvc_groups.iter().enumerate() {
            let s = grp.target_bus_index;
            let mut condensed = false;
            if enable_plant_condensation && !is_plant_internal[s] {
                let all_star = grp.members.iter().all(|m| {
                    let g = m.bus_index;
                    g != s && !is_plant_internal[g] && leaf_coupling[g].is_some_and(|c| c.nbr == s)
                });
                if all_star {
                    let alpha_sum: f64 = grp.members.iter().map(|m| m.alpha).sum();
                    let mut lambda_min = f64::INFINITY;
                    let mut lambda_max = f64::NEG_INFINITY;
                    let mut star_units = Vec::with_capacity(grp.members.len());
                    for m in &grp.members {
                        let g = m.bus_index;
                        let c = leaf_coupling[g].unwrap();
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
                        star_units.push(PoiRvcUnitSpec {
                            orig_g: g,
                            bus_entity: bus_entities[g],
                            y_gg: c.y_gg,
                            y_gs: c.y_gs,
                            y_sg: c.y_sg,
                            y_ss: Complex64::new(0.0, 0.0),
                            p_spec_pu: p_spec_full[g],
                            q_fixed_pu: q_fixed_full[g],
                            q_min_pu: m.q_min_pu,
                            q_max_pu: m.q_max_pu,
                            alpha,
                            q0_pu,
                            v_init: v_init_full[g],
                        });
                    }
                    poi_rvc_v_set[s] = Some(grp.v_set_pu);
                    poi_rvc_stars.push(PoiRvcStarSpec {
                        rvc_group_idx: g_idx,
                        host_perm_s: usize::MAX,
                        orig_s: s,
                        v_set_pu: grp.v_set_pu,
                        lambda_min,
                        lambda_max,
                        b_scale: y_diag_full[s].im.abs().max(1.0),
                        units: star_units,
                    });
                    condensed = true;
                }
            }
            if !condensed {
                global_rvc_indices.push(g_idx);
            }
        }

        if enable_plant_condensation {
            for g in 0..n_bus {
                if is_slack[g]
                    || is_plant_internal[g]
                    || !is_pv_base[g]
                    || rvc_member_flag[g]
                    || rvc_target_flag[g]
                {
                    continue;
                }
                let Some(c) = leaf_coupling[g] else {
                    continue;
                };
                let s = c.nbr;
                if is_plant_internal[s] {
                    continue;
                }
                let lim = bus_q_limits[g].unwrap_or(BusQLimits {
                    min_pu: f64::NEG_INFINITY,
                    max_pu: f64::INFINITY,
                });
                let v_set = pv_v_set[g];
                let v_init_g = Complex64::from_polar(v_set, v_init_full[g].arg());
                is_plant_internal[g] = true;
                terminal_units.push(TerminalUnitSpec {
                    orig_g: g,
                    orig_s: s,
                    host_perm_s: usize::MAX,
                    bus_entity: bus_entities[g],
                    y_gg: c.y_gg,
                    y_gs: c.y_gs,
                    y_sg: c.y_sg,
                    y_ss: Complex64::new(0.0, 0.0),
                    p_spec_pu: p_spec_full[g],
                    q_fixed_pu: q_fixed_full[g],
                    q_min_pu: lim.min_pu,
                    q_max_pu: lim.max_pu,
                    v_set_pu: v_set,
                    b_scale: c.y_gg.im.abs().max(1.0),
                    v_init: v_init_g,
                });
            }
        }

        // 5. Partition host buses into `[PQ | PV | Slack]` and slice `y_host` directly from `mat.y_bus`.
        let mut host_pq = Vec::new();
        let mut host_pv = Vec::new();
        let mut host_slack = Vec::new();
        for b in 0..n_bus {
            if is_plant_internal[b] {
                continue;
            }
            if is_slack[b] {
                host_slack.push(b);
            } else if poi_rvc_v_set[b].is_some() || (is_pv_base[b] && !rvc_member_flag[b]) {
                host_pv.push(b);
            } else {
                host_pq.push(b);
            }
        }
        let npq = host_pq.len();
        let npv = host_pv.len();
        let n_host = npq + npv + host_slack.len();
        if enable_plant_condensation && !host_slack.is_empty() && (npv + 2 * npq) == 0 {
            // A valid source can have only PV leaves attached to its slack(s).
            // Condensing every leaf then leaves no host Newton variables, but
            // the terminal plants still have nontrivial P/Q/control equations.
            // Keep the full augmented formulation rather than rejecting that
            // source or accepting an empty host residual. Retrying without
            // condensation terminates here once and preserves source validation.
            return Self::from_world(world, remote_groups_override, v_init_override, false);
        }
        if host_slack.is_empty() || (npv + 2 * npq) == 0 {
            return Err("invalid host bus partition (missing slack or empty active set)".into());
        }

        let mut perm_to_orig = Vec::with_capacity(n_host);
        perm_to_orig.extend_from_slice(&host_pq);
        perm_to_orig.extend_from_slice(&host_pv);
        perm_to_orig.extend_from_slice(&host_slack);

        let mut orig_to_host_perm = vec![usize::MAX; n_bus];
        for (perm, &orig) in perm_to_orig.iter().enumerate() {
            orig_to_host_perm[orig] = perm;
        }

        let mat = world.resource::<PowerFlowMat>();
        let y_host = slice_principal_submatrix_csc(mat, &perm_to_orig, &orig_to_host_perm);
        let mirror = mirror_positions(&y_host);
        let j_pat = JacobianCache::build_from_permuted(
            y_host.col_offsets(),
            y_host.row_indices(),
            npv,
            npq,
        );

        for u in &mut terminal_units {
            u.host_perm_s = orig_to_host_perm[u.orig_s];
        }
        for star in &mut poi_rvc_stars {
            star.host_perm_s = orig_to_host_perm[star.orig_s];
        }

        // 6. Build host injections, initial voltages, MeshedPvSpecs, and RemoteRvcSpecs.
        let mut s_base_pu = vec![Complex64::new(0.0, 0.0); n_host];
        let mut v_init = vec![Complex64::new(1.0, 0.0); n_host];
        for (perm, &orig) in perm_to_orig.iter().enumerate() {
            s_base_pu[perm] = Complex64::new(p_spec_full[orig], q_fixed_full[orig]);
            let mut v = v_init_full[orig];
            if let Some(v_set) = poi_rvc_v_set[orig] {
                if v_init_override.is_none() {
                    v = Complex64::from_polar(v_set, v.arg());
                }
            } else if perm >= npq && perm < npq + npv {
                v = Complex64::from_polar(pv_v_set[orig], v.arg());
            }
            v_init[perm] = v;
        }

        let mut meshed_pvs = Vec::new();
        for perm in npq..(npq + npv) {
            let orig = perm_to_orig[perm];
            if poi_rvc_v_set[orig].is_some() {
                continue;
            }
            let lim = bus_q_limits[orig].unwrap_or(BusQLimits {
                min_pu: f64::NEG_INFINITY,
                max_pu: f64::INFINITY,
            });
            meshed_pvs.push(MeshedPvSpec {
                local: LocalPvSpec {
                    perm_bus: perm,
                    orig_bus: orig,
                    v_set_pu: pv_v_set[orig],
                    q_fixed_pu: q_fixed_full[orig],
                    q_min_pu: lim.min_pu,
                    q_max_pu: lim.max_pu,
                    b_scale: y_diag_full[orig].im.abs().max(1.0),
                },
                bus_entity: bus_entities[orig],
            });
        }

        let mut remote_rvcs = Vec::with_capacity(global_rvc_indices.len());
        for g_idx in global_rvc_indices {
            let grp = &rvc_groups[g_idx];
            let target_orig = grp.target_bus_index;
            let target_perm = orig_to_host_perm[target_orig];
            let alpha_sum: f64 = grp.members.iter().map(|m| m.alpha).sum();
            let mut members = Vec::with_capacity(grp.members.len());
            let mut lambda_min = f64::INFINITY;
            let mut lambda_max = f64::NEG_INFINITY;
            for m in &grp.members {
                let orig = m.bus_index;
                let perm = orig_to_host_perm[orig];
                s_base_pu[perm].im = q_fixed_full[orig];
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
            remote_rvcs.push(RemoteRvcSpec {
                rvc_group_idx: g_idx,
                group: PreparedRemoteGroup {
                    target_perm_bus: target_perm,
                    target_orig_bus: target_orig,
                    v_set_pu: grp.v_set_pu,
                    members,
                    lambda_min,
                    lambda_max,
                    b_scale: y_diag_full[target_orig].im.abs().max(1.0),
                },
            });
        }

        let host_bus_entities = perm_to_orig
            .iter()
            .map(|&orig| bus_entities.get(orig).copied().flatten())
            .collect();
        let s_dir_pu = s_base_pu.clone();

        let grid = HostGrid {
            n_host,
            npq,
            npv,
            n_static_slack: n_host - npq - npv,
            n_dyn: 0,
            n_aux: 0,
            sbase,
            y_host,
            mirror,
            j_pat,
            s_base_pu,
            s_dir_pu,
            v_init,
            perm_to_orig,
            orig_to_host_perm,
            n_orig_buses: n_bus,
        };
        let catalog = HostEntityCatalog {
            orig_bus_entities: bus_entities,
            host_bus_entities,
        };

        Ok(Self {
            grid,
            catalog,
            terminal_units,
            poi_rvc_stars,
            meshed_pvs,
            remote_rvcs,
            total_rvc_groups: rvc_groups.len(),
            original_to_merged,
            gen_entities,
        })
    }

    /// Return a pre-populated [`KronHostBuilder`] so callers can compose additional plugins
    /// before calling `.build()`.
    pub fn into_builder<S: Solve + Default + Send + Sync + 'static>(
        self,
        qlim_cfg: QlimControlConfig,
    ) -> KronHostBuilder<S> {
        let mut builder = KronHostBuilder::<S>::new(self.grid, self.catalog)
            .insert_resource(qlim_cfg)
            .add_plugin(TerminalPlantPlugin)
            .add_plugin(PoiRvcStarPlugin)
            .add_plugin(MeshedPvPlugin)
            .add_plugin(RemoteRvcPlugin);

        let w = builder.world_mut();
        for spec in self.terminal_units {
            let st = TerminalUnitState::from_spec(&spec);
            w.spawn((spec, st));
        }
        for spec in self.poi_rvc_stars {
            let st = PoiRvcStarState::from_spec(&spec);
            w.spawn((spec, st));
        }
        for spec in self.meshed_pvs {
            w.spawn((spec, MeshedPvState::default()));
        }
        for spec in self.remote_rvcs {
            let st = RemoteRvcState::from_spec(&spec);
            w.spawn((spec, st));
        }
        builder
    }

    /// Assemble a full constrained [`KronHost`] with all needed archetype plugins mounted.
    pub fn into_host<S: Solve + Default + Send + Sync + 'static>(
        self,
        qlim_cfg: QlimControlConfig,
    ) -> KronHost<S> {
        self.into_builder::<S>(qlim_cfg).build()
    }
}

fn apply_warm_start_override(
    v_ov: &[Complex64],
    original_to_merged: Option<&[usize]>,
    pv_v_set: &mut [f64],
    v_init_full: &mut [Complex64],
) -> Result<(), String> {
    let n_bus = v_init_full.len();
    if v_ov.len() == n_bus {
        v_init_full.copy_from_slice(v_ov);
        for b in 0..n_bus {
            pv_v_set[b] = v_init_full[b].norm();
        }
        return Ok(());
    }
    if let Some(map) = original_to_merged {
        if v_ov.len() == map.len() {
            for (orig, &m) in map.iter().enumerate() {
                if m < n_bus {
                    v_init_full[m] = v_ov[orig];
                    pv_v_set[m] = v_ov[orig].norm();
                }
            }
            return Ok(());
        }
    }
    Err(format!(
        "v_init_override length {} does not match network buses {}",
        v_ov.len(),
        n_bus
    ))
}

fn detect_degree1_leaves(
    mat: &PowerFlowMat,
    full_mirror: &[usize],
) -> (Vec<Complex64>, Vec<Option<LeafCoupling>>) {
    let n_bus = mat.v_bus_init.len();
    let cp = mat.y_bus.col_offsets();
    let ri = mat.y_bus.row_indices();
    let yv = mat.y_bus.values();

    let mut y_diag_orig = vec![Complex64::new(0.0, 0.0); n_bus];
    let mut leaves = vec![None; n_bus];

    for col in 0..n_bus {
        let orig_g = mat.from_perm[col];
        let mut diag = Complex64::new(0.0, 0.0);
        let mut off_cnt = 0usize;
        let mut only_p = 0usize;

        for p in cp[col]..cp[col + 1] {
            let row = ri[p];
            if row == col {
                diag = yv[p];
            } else if yv[p].norm_sqr() > 0.0 {
                off_cnt += 1;
                only_p = p;
            }
        }
        y_diag_orig[orig_g] = diag;

        if off_cnt == 1 {
            let nbr_perm = ri[only_p];
            let y_sg = yv[only_p];
            let y_gs = yv[full_mirror[only_p]];
            if y_sg.norm_sqr() > MIN_COUPLING_NORM_SQR && y_gs.norm_sqr() > MIN_COUPLING_NORM_SQR {
                leaves[orig_g] = Some(LeafCoupling {
                    nbr: mat.from_perm[nbr_perm],
                    y_gg: diag,
                    y_gs,
                    y_sg,
                });
            }
        }
    }

    (y_diag_orig, leaves)
}

/// Extract the principal submatrix of `mat.y_bus` on `perm_to_orig` directly into CSC
/// without intermediate `CooMatrix` or `HashMap` allocations.
fn slice_principal_submatrix_csc(
    mat: &PowerFlowMat,
    perm_to_orig: &[usize],
    orig_to_host_perm: &[usize],
) -> CscMatrix<Complex64> {
    let n_host = perm_to_orig.len();
    let cp = mat.y_bus.col_offsets();
    let ri = mat.y_bus.row_indices();
    let yv = mat.y_bus.values();

    let mut col_offsets = Vec::with_capacity(n_host + 1);
    let mut row_indices = Vec::with_capacity(yv.len());
    let mut values = Vec::with_capacity(yv.len());
    let mut col_entries: Vec<(usize, Complex64)> = Vec::with_capacity(32);

    col_offsets.push(0);
    for &orig_c in perm_to_orig {
        let host_c = orig_to_host_perm[orig_c];
        let m_col = mat.to_perm[orig_c];
        col_entries.clear();
        let mut has_diag = false;

        for p in cp[m_col]..cp[m_col + 1] {
            let orig_r = mat.from_perm[ri[p]];
            let host_r = orig_to_host_perm[orig_r];
            if host_r != usize::MAX {
                if host_r == host_c {
                    has_diag = true;
                }
                col_entries.push((host_r, yv[p]));
            }
        }
        if !has_diag {
            col_entries.push((host_c, Complex64::new(0.0, 0.0)));
        }
        col_entries.sort_unstable_by_key(|&(r, _)| r);
        for &(r, val) in &col_entries {
            row_indices.push(r);
            values.push(val);
        }
        col_offsets.push(row_indices.len());
    }

    CscMatrix::try_from_csc_data(n_host, n_host, col_offsets, row_indices, values)
        .expect("principal submatrix CSC invariants violated")
}

/// Convenience helper: extract a source `World` and build a default constrained [`KronHost`].
pub fn build_constrained_host(
    source_world: &mut World,
    remote_groups_override: Option<&[RemoteVoltageGroup]>,
    v_init_override: Option<&[Complex64]>,
    qlim_cfg: QlimControlConfig,
) -> Result<(KronHost<DefaultSolver>, usize), String> {
    let bundle = ExtractedGridBundle::from_world(
        source_world,
        remote_groups_override,
        v_init_override,
        true,
    )?;
    let total_rvc = bundle.total_rvc_groups;
    Ok((bundle.into_host::<DefaultSolver>(qlim_cfg), total_rvc))
}
