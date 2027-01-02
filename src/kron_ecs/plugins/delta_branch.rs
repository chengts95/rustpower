//! Shared 2-port `Y_base + Delta_Y` GFEM stamping primitives for controllable branches
//! (e.g., standalone [`super::gfem_oltc`] and [`super::gfem_pst`]).
//!
//! Architectural invariant:
//! - The passive host backbone [`HostGrid::y_host`] remains 100% immutable and holds the
//!   baseline admittance `Y_base` (or `0` if the branch was omitted from `y_host`).
//! - Dynamic controllable branches compute `Delta_Y = Y_act - Y_base` and stamp exact
//!   incremental injections `(Delta_S_i, Delta_S_j)` and `4 x 4` polar tangents directly
//!   into Channel A (`PortStampTable`, diagonal `2 x 2` blocks) and Channel B (`BorderTable`,
//!   off-diagonal `2 x 2` couplings).
//! - When `Y_act == Y_base`, zero entries are emitted into either channel (`O(0)` overhead).

use num_complex::Complex64;

use crate::basic::ecs::elements::{TransformerDevice, trans_systems::closed_transformer_patch};

use super::super::{
    contract::{BorderHandle, BorderTable, HostGrid, PortStampEntry, PortStampTable},
    math::{TwoPortAdmittance, TwoPortLinearization},
};

/// Threshold below which incremental admittance or off-diagonal coupling is treated as zero.
pub const DELTA_BRANCH_EPS: f64 = 1e-14;

/// Convert a [`TransformerDevice`] into a system per-unit [`TwoPortAdmittance`] matching
/// `create_y_bus`'s exact scaling (`z_base = vn_lv_kv^2 / sbase`).
#[inline]
pub fn two_port_from_transformer(dev: &TransformerDevice, sbase: f64) -> TwoPortAdmittance {
    let z_base = (dev.vn_lv_kv * dev.vn_lv_kv) / sbase.max(1e-12);
    let p = closed_transformer_patch(dev).scale(z_base);
    TwoPortAdmittance {
        y_gg: p[(0, 0)],
        y_gs: p[(0, 1)],
        y_sg: p[(1, 0)],
        y_ss: p[(1, 1)],
    }
}

/// Elementwise difference `a - b` of two 2-port admittance matrices.
#[inline]
pub fn sub_two_port_y(a: TwoPortAdmittance, b: TwoPortAdmittance) -> TwoPortAdmittance {
    TwoPortAdmittance {
        y_gg: a.y_gg - b.y_gg,
        y_gs: a.y_gs - b.y_gs,
        y_sg: a.y_sg - b.y_sg,
        y_ss: a.y_ss - b.y_ss,
    }
}

/// Infinity norm of a 2-port complex admittance matrix.
#[inline]
pub fn max_abs_two_port_y(y: TwoPortAdmittance) -> f64 {
    y.y_gg
        .norm()
        .max(y.y_gs.norm())
        .max(y.y_sg.norm())
        .max(y.y_ss.norm())
}

/// Stamp the two diagonal `2 x 2` blocks and incremental powers of a 2-port delta branch
/// onto host permuted buses `(p_i, p_j)` via Channel A (`PortStampTable::accumulate`).
pub fn stamp_delta_branch_channel_a(
    ports: &mut PortStampTable,
    p_i: usize,
    p_j: usize,
    lin: &TwoPortLinearization,
) {
    ports.accumulate(PortStampEntry {
        host_perm_s: p_i,
        s_port: lin.s_g,
        dj: lin.j_gg,
        df: [0.0, 0.0],
        db: [0.0, 0.0],
        kappa: 0.0,
        rq_eff: 0.0,
    });
    ports.accumulate(PortStampEntry {
        host_perm_s: p_j,
        s_port: lin.s_s,
        dj: lin.j_ss_dir,
        df: [0.0, 0.0],
        db: [0.0, 0.0],
        kappa: 0.0,
        rq_eff: 0.0,
    });
}

/// Emit one directed off-diagonal coupling column from scalar variable `src` (`angle` or `vm`)
/// into destination bus `dst`'s P and Q balance rows (`dp`, `dq`).
fn emit_single_var_coupling(
    grid: &HostGrid,
    ports: &PortStampTable,
    border: &mut BorderTable,
    src_host_col: Option<usize>,
    src_border_col: Option<usize>,
    dst: usize,
    dp: f64,
    dq: f64,
) {
    let n_active = grid.n_active();
    let npq = grid.npq;

    let mut u_col: Vec<(usize, f64)> = Vec::new();
    let mut vm_border_couplings: Vec<(usize, f64)> = Vec::new();

    if dst < n_active {
        let mut p_eff = dp;
        if let Some(pe) = ports.get_by_host(dst)
            && pe.kappa != 0.0
        {
            p_eff -= pe.kappa * dq;
        }
        if p_eff.abs() > DELTA_BRANCH_EPS {
            u_col.push((dst, p_eff));
        }
        if dq.abs() > DELTA_BRANCH_EPS {
            if dst < npq {
                u_col.push((n_active + dst, dq));
            } else if let Some(vm_b_row) = border.vm_border_of(dst) {
                vm_border_couplings.push((vm_b_row, dq));
            }
        }
    } else if dq.abs() > DELTA_BRANCH_EPS
        && let Some(vm_b_row) = border.vm_border_of(dst)
    {
        vm_border_couplings.push((vm_b_row, dq));
    }

    if u_col.is_empty() && vm_border_couplings.is_empty() {
        return;
    }

    let handle = border.alloc_port(None);
    let port = border.port_mut(handle);
    port.u_col = u_col;
    port.w_row.clear();
    port.c_row.clear();
    if let Some(col) = src_host_col {
        port.w_row.push((col, 1.0));
    } else if let Some(b_col) = src_border_col {
        port.c_row.push((b_col, 1.0));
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

/// Emit exact off-diagonal `2 x 2` cross-bus couplings `j_gs` (`p_j -> p_i`) and `j_sg`
/// (`p_i -> p_j`) of a 2-port delta branch via Channel B (`BorderTable`).
pub fn emit_delta_branch_channel_b(
    grid: &HostGrid,
    ports: &PortStampTable,
    border: &mut BorderTable,
    p_i: usize,
    p_j: usize,
    lin: &TwoPortLinearization,
) {
    if p_i == p_j {
        return;
    }
    let n_active = grid.n_active();
    let npq = grid.npq;

    // Direction 1: source = p_j -> destination = p_i (block j_gs)
    if p_j < n_active {
        emit_single_var_coupling(
            grid,
            ports,
            border,
            Some(p_j),
            None,
            p_i,
            lin.j_gs[0][0],
            lin.j_gs[1][0],
        );
    }
    if p_j < npq {
        emit_single_var_coupling(
            grid,
            ports,
            border,
            Some(n_active + p_j),
            None,
            p_i,
            lin.j_gs[0][1],
            lin.j_gs[1][1],
        );
    } else if let Some(src_vm_b) = border.vm_border_of(p_j) {
        emit_single_var_coupling(
            grid,
            ports,
            border,
            None,
            Some(src_vm_b),
            p_i,
            lin.j_gs[0][1],
            lin.j_gs[1][1],
        );
    }

    // Direction 2: source = p_i -> destination = p_j (block j_sg)
    if p_i < n_active {
        emit_single_var_coupling(
            grid,
            ports,
            border,
            Some(p_i),
            None,
            p_j,
            lin.j_sg[0][0],
            lin.j_sg[1][0],
        );
    }
    if p_i < npq {
        emit_single_var_coupling(
            grid,
            ports,
            border,
            Some(n_active + p_i),
            None,
            p_j,
            lin.j_sg[0][1],
            lin.j_sg[1][1],
        );
    } else if let Some(src_vm_b) = border.vm_border_of(p_i) {
        emit_single_var_coupling(
            grid,
            ports,
            border,
            None,
            Some(src_vm_b),
            p_j,
            lin.j_sg[0][1],
            lin.j_sg[1][1],
        );
    }
}

/// Push host-equation column entries (`u_col`) and VM-border row couplings (`c_row` updates)
/// for a scalar control variable `u` whose port power derivatives at `(p_i, p_j)` are
/// `(ds_i_du, ds_j_du)`.
pub fn build_two_port_control_column(
    grid: &HostGrid,
    ports: &PortStampTable,
    border: &BorderTable,
    p_i: usize,
    p_j: usize,
    ds_i_du: Complex64,
    ds_j_du: Complex64,
) -> (Vec<(usize, f64)>, Vec<(usize, f64)>) {
    let n_active = grid.n_active();
    let npq = grid.npq;
    let mut u_col = Vec::with_capacity(4);
    let mut vm_border_couplings = Vec::new();

    for &(p, ds) in &[(p_i, ds_i_du), (p_j, ds_j_du)] {
        if p < n_active {
            let mut dp = ds.re;
            if let Some(pe) = ports.get_by_host(p)
                && pe.kappa != 0.0
            {
                dp -= pe.kappa * ds.im;
            }
            if dp.abs() > DELTA_BRANCH_EPS {
                u_col.push((p, dp));
            }
            if ds.im.abs() > DELTA_BRANCH_EPS {
                if p < npq {
                    u_col.push((n_active + p, ds.im));
                } else if let Some(vm_b) = border.vm_border_of(p) {
                    vm_border_couplings.push((vm_b, ds.im));
                }
            }
        } else if ds.im.abs() > DELTA_BRANCH_EPS
            && let Some(vm_b) = border.vm_border_of(p)
        {
            vm_border_couplings.push((vm_b, ds.im));
        }
    }

    (u_col, vm_border_couplings)
}
