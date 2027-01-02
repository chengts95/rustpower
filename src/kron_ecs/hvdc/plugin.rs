//! GFEM AC–DC coupling plugin (`HvdcPlugin`) integrating decoupled [`HvdcNetwork`] elements
//! onto an AC [`super::super::host::KronHost`] via Channel A (`PortStampTable`) and Channel B
//! (`BorderTable`).
//!
//! Architectural invariant (EMT-AVM decoupling):
//! - Zero DC buses ever enter the AC host `Y_bus` or CSC sparsity pattern.
//! - Each [`HvdcElement`] solves its DC network (`G_dc * U - I = 0`) and LCC converter stations
//!   locally in `SolverPre / Condense1Port`, stamping exact diagonal AC port tangents into
//!   Channel A and exact cross-station `dS_c / d|V_j|` couplings into Channel B (`<= M` scalar
//!   borders, `0` when AC converter buses have fixed voltage magnitudes).

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use num_complex::Complex64;

use super::lcc::{HvdcNetwork, HvdcSolution, HvdcWarmState};
use crate::kron_ecs::contract::{
    BorderHandle, BorderTable, DofOwnershipTable, HostGrid, HostState, PortStampEntry,
    PortStampTable, PreSet, SolverPre, SolverReset, SolverValidate, ValidateSet,
};

const HVDC_LOCAL_TOL: f64 = 1e-12;
const HVDC_LOCAL_MAX_ITER: usize = 32;
const OFF_DIAG_EPS: f64 = 1e-13;

/// ECS component wrapping one decoupled HVDC network (`DcGrid` + converter stations) attached to
/// an AC [`crate::kron_ecs::KronHost`].
#[derive(Component, Clone, Debug)]
pub struct HvdcElement {
    pub network: HvdcNetwork,
    pub warm: HvdcWarmState,
    pub last_solution: Option<HvdcSolution>,
}

impl HvdcElement {
    pub fn new(network: HvdcNetwork) -> Self {
        Self {
            network,
            warm: HvdcWarmState::default(),
            last_solution: None,
        }
    }
}

/// Plugin registering [`HvdcElement`] condensation and Channel-B cross-station border emission.
#[derive(Default)]
pub struct HvdcPlugin;

impl Plugin for HvdcPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            SolverValidate,
            hvdc_claim_dofs_system.in_set(ValidateSet::ClaimDofs),
        )
        .add_systems(SolverReset, hvdc_reset_system)
        .add_systems(
            SolverPre,
            (
                hvdc_condense_channel_a_system.in_set(PreSet::Condense1Port),
                hvdc_emit_channel_b_system.in_set(PreSet::EmitBorders),
            ),
        );
    }
}

fn hvdc_claim_dofs_system(mut dofs: ResMut<DofOwnershipTable>, q: Query<&HvdcElement>) {
    for elem in q.iter() {
        for st in &elem.network.lcc_stations {
            if st.in_service && st.ac_bus < dofs.bits.len() {
                dofs.set(st.ac_bus, DofOwnershipTable::EXTERNAL_PORT);
            }
        }
    }
}

fn hvdc_reset_system(mut q: Query<&mut HvdcElement>) {
    for mut elem in q.iter_mut() {
        elem.warm.initialized = false;
        elem.warm.z.clear();
        elem.last_solution = None;
    }
}

fn hvdc_condense_channel_a_system(
    grid: Res<HostGrid>,
    mut state: ResMut<HostState>,
    mut ports: ResMut<PortStampTable>,
    mut q: Query<&mut HvdcElement>,
) {
    let sbase = grid.sbase.max(1e-9);
    for mut elem in q.iter_mut() {
        let m_st = elem.network.lcc_stations.len();
        if m_st == 0 {
            continue;
        }
        let mut vm_ac_pu = Vec::with_capacity(m_st);
        let mut perm_buses = Vec::with_capacity(m_st);
        let mut valid = true;
        for st in &elem.network.lcc_stations {
            let p_bus = grid
                .orig_to_host_perm
                .get(st.ac_bus)
                .copied()
                .unwrap_or(usize::MAX);
            if p_bus >= grid.n_host {
                state.last_error = Some(format!(
                    "HvdcElement LCC station AC bus {} not found in HostGrid",
                    st.ac_bus
                ));
                valid = false;
                break;
            }
            perm_buses.push(p_bus);
            vm_ac_pu.push(state.v[p_bus].norm());
        }
        if !valid {
            continue;
        }

        let elem_ref = elem.as_mut();
        match elem_ref.network.solve_local(
            &vm_ac_pu,
            Some(&mut elem_ref.warm),
            HVDC_LOCAL_TOL,
            HVDC_LOCAL_MAX_ITER,
        ) {
            Ok(sol) => {
                if !sol.converged {
                    state.extra_mismatch = state.extra_mismatch.max(sol.max_residual);
                }
                for (c, st) in elem_ref.network.lcc_stations.iter().enumerate() {
                    if !st.in_service {
                        continue;
                    }
                    let p_bus = perm_buses[c];
                    let st_sol = &sol.stations[c];
                    let dp_dvm = sol.dp_ac_dvm[(c, c)] / sbase;
                    let dq_dvm = sol.dq_ac_dvm[(c, c)] / sbase;
                    ports.entries.push(PortStampEntry {
                        host_perm_s: p_bus,
                        s_port: Complex64::new(
                            st_sol.p_ac_leaving_mw / sbase,
                            st_sol.q_ac_leaving_mvar / sbase,
                        ),
                        dj: [[0.0, dp_dvm], [0.0, dq_dvm]],
                        df: [0.0, 0.0],
                        db: [0.0, 0.0],
                        kappa: 0.0,
                        rq_eff: 0.0,
                    });
                }
                elem_ref.last_solution = Some(sol);
            }
            Err(err) => {
                state.last_error = Some(err);
            }
        }
    }
}

fn hvdc_emit_channel_b_system(
    grid: Res<HostGrid>,
    mut border: ResMut<BorderTable>,
    q: Query<&HvdcElement>,
) {
    let sbase = grid.sbase.max(1e-9);
    let npq = grid.npq;
    let n_active = grid.n_active();

    for elem in q.iter() {
        let Some(sol) = elem.last_solution.as_ref() else {
            continue;
        };
        let m_st = elem.network.lcc_stations.len();
        if m_st < 2 {
            continue;
        }
        let perm_buses: Vec<usize> = elem
            .network
            .lcc_stations
            .iter()
            .map(|st| {
                grid.orig_to_host_perm
                    .get(st.ac_bus)
                    .copied()
                    .unwrap_or(usize::MAX)
            })
            .collect();

        // For each source station `j`, if its AC voltage magnitude `|V_j|` is free (PQ or VM-bordered),
        // emit at most 1 scalar auxiliary port `z_j = Delta |V_j|` carrying all off-diagonal couplings
        // `d(P_c, Q_c)/d|V_j|` for `c != j`.
        for j in 0..m_st {
            if !elem.network.lcc_stations[j].in_service {
                continue;
            }
            let q_bus = perm_buses[j];
            if q_bus >= grid.n_host {
                continue;
            }
            let src_vm_border = if q_bus < npq {
                None
            } else {
                match border.vm_border_of(q_bus) {
                    Some(b_idx) => Some(b_idx),
                    None => continue, // Fixed-|V| PV or Slack bus -> Delta|V_j| = 0 -> zero border needed!
                }
            };

            let mut u_col: Vec<(usize, f64)> = Vec::new();
            let mut vm_border_couplings: Vec<(usize, f64)> = Vec::new();

            for c in 0..m_st {
                if c == j || !elem.network.lcc_stations[c].in_service {
                    continue;
                }
                let p_bus = perm_buses[c];
                if p_bus >= n_active {
                    continue;
                }
                let dp = sol.dp_ac_dvm[(c, j)] / sbase;
                let dq = sol.dq_ac_dvm[(c, j)] / sbase;
                if dp.abs() > OFF_DIAG_EPS {
                    u_col.push((p_bus, dp));
                }
                if dq.abs() > OFF_DIAG_EPS {
                    if p_bus < npq {
                        u_col.push((n_active + p_bus, dq));
                    } else if let Some(vm_b_row) = border.vm_border_of(p_bus) {
                        vm_border_couplings.push((vm_b_row, dq));
                    }
                }
            }

            if u_col.is_empty() && vm_border_couplings.is_empty() {
                continue;
            }

            let handle = border.alloc_port(None);
            let port = border.port_mut(handle);
            port.u_col = u_col;
            port.w_row.clear();
            port.c_row.clear();
            if q_bus < npq {
                port.w_row.push((n_active + q_bus, 1.0));
            } else if let Some(src_b) = src_vm_border {
                port.c_row.push((src_b, 1.0));
            }
            port.c_row.push((handle.0, -1.0));
            port.phi = 0.0;
            for (vm_b_row, val) in vm_border_couplings {
                border
                    .port_mut(BorderHandle(vm_b_row))
                    .c_row
                    .push((handle.0, val));
            }
        }
    }
}
