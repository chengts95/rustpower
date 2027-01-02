//! Pure-Matrix, Element-Agnostic & Recursive DC Power-Flow Cold-Start (`dc_init`).
//!
//! Architecture:
//! - Extracts effective DC susceptance `b_ij = |Y_ij|` and unambiguous phase shift
//!   `phi_ij in (-pi, pi]` directly from `(Y_ij, Y_ji)` using `HostGrid.y_host` + `mirror`
//!   (and `TieBoundaryPort.adm` on inter-subdomain ties) — **zero** queries on `TransformerDevice`,
//!   `PiBranch`, or `Trafo3W`, and exact even for 150-deg European Yd5 transformers and negative-X lines!
//! - Natively supports **0-Slack** physical droop references (`VscActiveControl::GfmAngle`) by adding
//!   exact Norton droop stiffness `g_droop = 1 / (X_f + k_droop)` onto the DC Laplacian diagonal.
//! - Natively supports **arbitrary `D`-level `SubdomainHost` trees** via exact bottom-up DC Schur
//!   condensation and top-down angle recovery (zero special cases for 1-port vs multi-port ties,
//!   parallel transformers, or islanded GFM / passive subgrids).

use std::f64::consts::PI;

use bevy_ecs::prelude::*;
use nalgebra_sparse::{CooMatrix, CscMatrix};
use num_complex::Complex64;

use crate::basic::solver::Solve;

use super::{contract::*, host::*, plugins::*, subdomain::*, v2_model::*};

#[inline]
fn wrap_pi(mut rad: f64) -> f64 {
    while rad > PI {
        rad -= 2.0 * PI;
    }
    while rad <= -PI {
        rad += 2.0 * PI;
    }
    rad
}

/// Pure-matrix extraction of DC susceptance `b_ij > 0` and unambiguous phase shift `phi_ij`
/// (`from i -> to j`, in `(-pi, pi]`) directly from the off-diagonal pair `(Y_ij, Y_ji)`.
///
/// Convention: with turns ratio `a = t * exp(+j * phi_ij)` on port `i`:
/// `Y_ij = -(y_s / t) * exp(+j * phi_ij)` and `Y_ji = -(y_s / t) * exp(-j * phi_ij)`,
/// giving DC flow `P_{i->j} = b_ij * (theta_i - theta_j - phi_ij)`.
#[inline]
pub fn extract_dc_branch_b_phi(y_ij: Complex64, y_ji: Complex64) -> (f64, f64) {
    extract_dc_branch_b_phi_signed(y_ij, y_ji, false)
}

/// Signed-susceptance variant of [`extract_dc_branch_b_phi`]: when `signed_b = true`, preserves
/// negative DC susceptance on capacitive / negative-reactance symmetric branches (e.g., series
/// capacitors and PSS/E 3-winding transformer negative-X star legs).
#[inline]
fn extract_dc_branch_b_phi_signed(y_ij: Complex64, y_ji: Complex64, signed_b: bool) -> (f64, f64) {
    let m_ij = y_ij.norm();
    let m_ji = y_ji.norm();
    let b_mag = 0.5 * (m_ij + m_ji);
    if b_mag <= 1e-15 {
        return (0.0, 0.0);
    }
    // Symmetric branches (standard lines, non-shifting trafos, negative-X series capacitors / 3W legs)
    if (y_ij - y_ji).norm() <= 1e-11 * b_mag {
        let b = if signed_b && y_ij.im < 0.0 {
            -b_mag
        } else {
            b_mag
        };
        return (b, 0.0);
    }
    // Y_ij * conj(Y_ji) = |y_s / t|^2 * exp(+j * 2 * phi_ij)
    let prod = y_ij * y_ji.conj();
    let mut phi = 0.5 * prod.arg();
    // Resolve the 180-deg ambiguity using inductive branch half-plane: Im(y_s) < 0.
    let (s, c) = phi.sin_cos();
    let y_test = (-y_ij) * Complex64::new(c, -s);
    if y_test.im > 0.0 {
        phi = wrap_pi(phi + PI);
    }
    (b_mag, phi)
}

/// Condensed DC Schur response returned from a child [`SubdomainHost`] to its parent.
struct ChildDcCondensed {
    /// Active parent tie slots `(slot, parent_perm, b_tie, phi_parent_to_child)`.
    active_ties: Vec<(usize, usize, f64, f64)>,
    /// Number of active (unknown) buses inside the child (`n_dc_unknown`).
    n_child_unknown: usize,
    /// Map `child_perm -> dc_unknown_idx` (`usize::MAX` if pinned by child Slack).
    child_perm_to_dc: Vec<usize>,
    /// Pinned child angles (only valid for child Slack buses).
    child_pinned_theta: Vec<f64>,
    /// Zero-boundary child angle vector `theta_0` (length `n_child_unknown`).
    theta_0: Vec<f64>,
    /// Sensitivity columns `psi_q` (`active_ties.len()` columns, each of length `n_child_unknown`).
    psi_cols: Vec<Vec<f64>>,
    /// Recursive grandchild condensed records (in deterministic `Entity` order).
    grandchildren: Vec<(Entity, ChildDcCondensed)>,
    /// Exact DC Schur stiffness matrix `B_schur` (`b_act x b_act`, row-major) stamped onto parent.
    b_schur: Vec<f64>,
    /// Exact DC Schur RHS contribution (`b_act`) added onto parent's `P_rhs[parent_perm]`.
    p_schur_rhs: Vec<f64>,
    /// Whether the child was solved as an energized island (already applied internally).
    solved_as_island: bool,
}

/// Assemble `(n_unknown, perm_to_dc, pinned_theta, b_coo, rhs)` for a single host's internal network
/// (pure `Y_host` + `mirror`, 0-Slack `GfmAngle` droop stiffness, and 1-port device scheduled `P`).
///
/// When `allow_loss_balance = true` (standalone top-level host with no attached subdomains),
/// detects per-island lossless-DC slack overflow (`|P_net| > 0.35 * b_slack` when both non-slack
/// generation and load exist) and proportionally distributes the net AC-loss surplus across
/// non-slack injections so a single continental Slack bus is never twisted beyond its AC basin.
fn assemble_local_dc_system<S: Solve + Default + Send + Sync + 'static>(
    host: &mut KronHost<S>,
    extra_tie_b_child: &[(usize, f64, f64)], // (child_perm, b_tie, phi_parent_to_child)
    signed_b: bool,
    allow_loss_balance: bool,
) -> (usize, Vec<usize>, Vec<f64>, CooMatrix<f64>, Vec<f64>) {
    let world = host.world_mut();
    let grid = world.resource::<HostGrid>().clone();
    let state = world.resource::<HostState>().clone();
    let n_host = grid.n_host;
    let n_active = grid.n_active();
    let n_static_slack = grid.n_static_slack;

    // 1. Identify angle-pinned buses (static slacks + NativeGlobal dynamic PinVa buses).
    let mut is_pinned = vec![false; n_host];
    let mut pinned_theta = vec![0.0_f64; n_host];
    for p in n_active..(n_active + n_static_slack) {
        is_pinned[p] = true;
        pinned_theta[p] = state.v_a[p];
    }
    if grid.n_dyn > 0 {
        let mut q_pin = world.query::<(&PermIdx, &PinVa)>();
        for (perm, pin) in q_pin.iter(world) {
            if perm.0 < n_host {
                is_pinned[perm.0] = true;
                pinned_theta[perm.0] = pin.target_va_rad;
            }
        }
    }

    let mut perm_to_dc = vec![usize::MAX; n_host];
    let mut n_unknown = 0usize;
    for p in 0..n_host {
        if !is_pinned[p] {
            perm_to_dc[p] = n_unknown;
            n_unknown += 1;
        }
    }

    let mut coo = CooMatrix::<f64>::new(n_unknown, n_unknown);
    let mut rhs = vec![0.0_f64; n_unknown];
    if n_unknown == 0 {
        return (0, perm_to_dc, pinned_theta, coo, rhs);
    }

    let alpha = state.loading_alpha;
    for p in 0..n_host {
        let u = perm_to_dc[p];
        if u != usize::MAX {
            rhs[u] = grid.s_base_pu[p].re + (alpha - 1.0) * grid.s_dir_pu[p].re;
        }
    }

    // 2. Scheduled active power & 0-Slack `GfmAngle` droop stiffness from 1-port devices.
    //    Accumulate scheduled power BEFORE loss-balancing so the net island active-power
    //    surplus reflects all active devices accurately.
    let mut has_gfm_droop = false;
    {
        let mut q_tu = world.query::<&TerminalUnitSpec>();
        for spec in q_tu.iter(world) {
            if spec.host_perm_s < n_host {
                let u = perm_to_dc[spec.host_perm_s];
                if u != usize::MAX {
                    rhs[u] += alpha * spec.p_spec_pu;
                }
            }
        }
    }
    {
        let mut q_sp = world.query::<(&HostOrigBus, &StarPlant)>();
        for (orig, sp) in q_sp.iter(world) {
            if !sp.in_service || orig.0 >= grid.orig_to_host_perm.len() {
                continue;
            }
            let p = grid.orig_to_host_perm[orig.0];
            if p < n_host {
                let u = perm_to_dc[p];
                if u != usize::MAX {
                    let p_tot: f64 = sp.units.iter().map(|unit| unit.p_spec_pu).sum();
                    rhs[u] += alpha * p_tot;
                }
            }
        }
    }
    {
        let mut q_st = world.query::<(&HostOrigBus, &Storage)>();
        for (orig, st) in q_st.iter(world) {
            if !st.in_service || orig.0 >= grid.orig_to_host_perm.len() {
                continue;
            }
            let p = grid.orig_to_host_perm[orig.0];
            if p < n_host {
                let u = perm_to_dc[p];
                if u != usize::MAX {
                    rhs[u] -= st.p_set_pu;
                }
            }
        }
    }
    {
        let mut q_vsc = world.query::<(&PowerPort, &VscConverter, &VscControl)>();
        for (port, conv, ctrl) in q_vsc.iter(world) {
            if !conv.in_service || port.bus >= n_host {
                continue;
            }
            let u = perm_to_dc[port.bus];
            if u == usize::MAX {
                continue;
            }
            match ctrl.active {
                VscActiveControl::AcPower { p_inj_pu } => rhs[u] += p_inj_pu,
                VscActiveControl::DcPower { p_dc_in_pu } => rhs[u] += p_dc_in_pu,
                VscActiveControl::FrequencyDroop { p_ref_pu, .. } => rhs[u] += p_ref_pu,
                VscActiveControl::GfmAngle {
                    p_ref_pu,
                    k_droop_rad_per_pu,
                    delta_ref_rad,
                } => {
                    has_gfm_droop = true;
                    let denom = (conv.x_pu.abs() + k_droop_rad_per_pu.abs()).max(1e-6);
                    let g_droop = 1.0 / denom;
                    coo.push(u, u, g_droop);
                    rhs[u] += g_droop * delta_ref_rad + (k_droop_rad_per_pu / denom) * p_ref_pu;
                }
            }
        }
    }

    // 2b. Optional per-island lossless-DC slack-overflow loss balancing.
    //     Guards small/normal grids (`|P_net| <= 0.35 * b_slack` or radial Slack-only feeders)
    //     while preventing continental grids (e.g. 70k with ~16.8 GW AC loss surplus into 1 Slack)
    //     from wrapping the single Slack transformer by hundreds of degrees in lossless DC.
    let cp = grid.y_host.col_offsets();
    let ri = grid.y_host.row_indices();
    let vals = grid.y_host.values();
    let mirror = &grid.mirror;

    if allow_loss_balance && extra_tie_b_child.is_empty() && !has_gfm_droop {
        // Compute connected components on `y_host` in O(N + nnz).
        let mut comp = vec![usize::MAX; n_host];
        let mut n_comp = 0usize;
        let mut stack = Vec::new();
        for start in 0..n_host {
            if comp[start] != usize::MAX {
                continue;
            }
            let cid = n_comp;
            n_comp += 1;
            comp[start] = cid;
            stack.push(start);
            while let Some(u) = stack.pop() {
                for idx in cp[u]..cp[u + 1] {
                    let v = ri[idx];
                    if comp[v] == usize::MAX && vals[idx].norm_sqr() > 1e-30 {
                        comp[v] = cid;
                        stack.push(v);
                    }
                }
            }
        }

        let mut p_net = vec![0.0_f64; n_comp];
        let mut p_pos = vec![0.0_f64; n_comp];
        let mut p_neg = vec![0.0_f64; n_comp];
        let mut b_slack = vec![0.0_f64; n_comp];
        for p in 0..n_host {
            let cid = comp[p];
            let u = perm_to_dc[p];
            if u != usize::MAX {
                let pi = rhs[u];
                p_net[cid] += pi;
                if pi > 0.0 {
                    p_pos[cid] += pi;
                } else {
                    p_neg[cid] += -pi;
                }
            } else {
                for idx in cp[p]..cp[p + 1] {
                    if ri[idx] != p {
                        b_slack[cid] += vals[idx].norm();
                    }
                }
            }
        }
        for p in 0..n_host {
            let u = perm_to_dc[p];
            if u == usize::MAX {
                continue;
            }
            let cid = comp[p];
            let p_abs_sum = p_pos[cid] + p_neg[cid];
            if b_slack[cid] > 1e-9
                && p_pos[cid] > 1e-6
                && p_neg[cid] > 1e-6
                && p_net[cid].abs() > 0.35 * b_slack[cid]
                && p_abs_sum > 1e-12
            {
                let pi = rhs[u];
                rhs[u] -= p_net[cid] * (pi.abs() / p_abs_sum);
            }
        }
    }

    // 3. Pure-matrix DC Laplacian + exact phase-shift RHS from `Y_host` + `mirror`!
    for j in 0..n_host {
        for idx in cp[j]..cp[j + 1] {
            let i = ri[idx];
            if i == j {
                continue;
            }
            let y_ij = vals[idx];
            let y_ji = vals[mirror[idx]];
            let (b, phi_ij) = extract_dc_branch_b_phi_signed(y_ij, y_ji, signed_b);
            if b.abs() <= 1e-15 {
                continue;
            }
            let ui = perm_to_dc[i];
            if ui == usize::MAX {
                continue;
            }
            coo.push(ui, ui, b);
            rhs[ui] += b * phi_ij;
            let uj = perm_to_dc[j];
            if uj != usize::MAX {
                coo.push(ui, uj, -b);
            } else {
                rhs[ui] += b * pinned_theta[j];
            }
        }
    }

    // 4. Child-side boundary tie diagonal & phase-shift injection (for subdomain condensation).
    for &(child_perm, b_tie, phi_parent_to_child) in extra_tie_b_child {
        if child_perm < n_host {
            let u = perm_to_dc[child_perm];
            if u != usize::MAX {
                coo.push(u, u, b_tie);
                // phi_{child -> parent} = -phi_{parent -> child}
                rhs[u] -= b_tie * phi_parent_to_child;
            }
        }
    }

    (n_unknown, perm_to_dc, pinned_theta, coo, rhs)
}

/// Apply solved DC angles `theta_dc` to `HostState`, set voltage-pinned magnitudes from `PinVm`,
/// optionally execute a 1-step phase-aligned linearized `Q-V` warm-up on PQ buses (`B'' dV = dQ/V`),
/// and warm-start 1-port device internal angles.
fn apply_dc_angles_to_host<S: Solve + Default + Send + Sync + 'static>(
    host: &mut KronHost<S>,
    perm_to_dc: &[usize],
    pinned_theta: &[f64],
    theta_dc: &[f64],
    run_qv_warmup: bool,
) {
    let world = host.world_mut();
    let grid = world.resource::<HostGrid>().clone();
    let n_host = perm_to_dc.len();

    // Collect explicit `PinVm` setpoints (covers DynamicNode PV / Slack buses whose `v_init`
    // defaults to flat `1.0` when no external warm-start state is provided).
    let mut pin_vm_map = vec![None; n_host];
    {
        let mut q_vm = world.query::<(&PermIdx, &PinVm)>();
        for (perm, vm) in q_vm.iter(world) {
            if perm.0 < n_host {
                pin_vm_map[perm.0] = Some(vm.target_vm_pu);
            }
        }
    }

    let mut full_theta = vec![0.0_f64; n_host];
    let mut full_vm = vec![1.0_f64; n_host];
    {
        let mut state = world.resource_mut::<HostState>();
        for p in 0..n_host {
            let va = if perm_to_dc[p] != usize::MAX {
                theta_dc[perm_to_dc[p]]
            } else {
                pinned_theta[p]
            };
            let vm = pin_vm_map[p].unwrap_or_else(|| state.v_m[p]).max(1e-4);
            full_theta[p] = va;
            full_vm[p] = vm;
            let (sin, cos) = va.sin_cos();
            state.v_a[p] = va;
            state.v_m[p] = vm;
            state.v[p] = Complex64::new(vm * cos, vm * sin);
            state.inv_vmag[p] = 1.0 / vm;
        }
    }

    // Optional 1-step phase-aligned linearized Q-V warm-up (`B'' dV = (Q_spec - Q_calc) / |V|`)
    // on standalone flat hosts with both PQ and voltage-pinned buses. Pulls PQ voltage magnitudes
    // into the AC Newton basin in one O(N) sparse solve (critical on large EHV / high-shunt grids).
    let has_1port_reactive = {
        let n_vsc = world.query::<&VscConverter>().iter(world).count();
        let n_st = world.query::<&Storage>().iter(world).count();
        let n_tu = world.query::<&TerminalUnitSpec>().iter(world).count();
        let n_sp = world.query::<&StarPlant>().iter(world).count();
        (n_vsc + n_st + n_tu + n_sp) > 0
    };
    if run_qv_warmup && !has_1port_reactive {
        let mut perm_to_pq = vec![usize::MAX; n_host];
        let mut n_pq = 0usize;
        let n_static = grid.n_static_buses();
        for p in 0..n_host {
            let is_pq = if p < n_static {
                p < grid.npq && pin_vm_map[p].is_none()
            } else {
                pin_vm_map[p].is_none()
            };
            if is_pq {
                perm_to_pq[p] = n_pq;
                n_pq += 1;
            }
        }
        if n_pq > 0 && n_pq < n_host {
            let cp = grid.y_host.col_offsets();
            let ri = grid.y_host.row_indices();
            let vals = grid.y_host.values();
            let mirror = &grid.mirror;
            let alpha = world.resource::<HostState>().loading_alpha;

            // Phase-aligned B'' matrix: diagonal `-Im(Y_ii)`, off-diagonal `-Im(Y_ij * exp(-j phi_ij))`
            // (reduces identically to `-Im(Y_ij)` for non-shifting branches, and stays exact on 150-deg Yd5).
            let mut bpp_coo = CooMatrix::<f64>::new(n_pq, n_pq);
            for j in 0..n_host {
                let qj = perm_to_pq[j];
                if qj == usize::MAX {
                    continue;
                }
                for idx in cp[j]..cp[j + 1] {
                    let i = ri[idx];
                    let qi = perm_to_pq[i];
                    if qi == usize::MAX {
                        continue;
                    }
                    let b_val = if i == j {
                        -vals[idx].im
                    } else {
                        let (_, phi_ij) =
                            extract_dc_branch_b_phi_signed(vals[idx], vals[mirror[idx]], false);
                        if phi_ij == 0.0 {
                            -vals[idx].im
                        } else {
                            let (s, c) = phi_ij.sin_cos();
                            -(vals[idx] * Complex64::new(c, -s)).im
                        }
                    };
                    if b_val.abs() > 1e-15 {
                        bpp_coo.push(qi, qj, b_val);
                    }
                }
            }

            // Compute Q_calc at (full_vm, full_theta)
            let v_vec: Vec<Complex64> = (0..n_host)
                .map(|p| Complex64::from_polar(full_vm[p], full_theta[p]))
                .collect();
            let mut iv = vec![Complex64::new(0.0, 0.0); n_host];
            for j in 0..n_host {
                let vj = v_vec[j];
                for idx in cp[j]..cp[j + 1] {
                    iv[ri[idx]] += vals[idx] * vj;
                }
            }
            let mut dq = vec![0.0_f64; n_pq];
            for p in 0..n_host {
                let qp = perm_to_pq[p];
                if qp != usize::MAX {
                    let s_calc = v_vec[p] * iv[p].conj();
                    let q_spec = grid.effective_s_inj(p, alpha).im;
                    dq[qp] = (q_spec - s_calc.im) / full_vm[p].max(0.2);
                }
            }

            let mut rhs_cols = vec![dq];
            if solve_dc_multi_rhs::<S>(&bpp_coo, &mut rhs_cols).is_ok() {
                let dv = &rhs_cols[0];
                if dv.iter().all(|x| x.is_finite()) {
                    let mut state = world.resource_mut::<HostState>();
                    for p in 0..n_host {
                        let qp = perm_to_pq[p];
                        if qp != usize::MAX {
                            let vm = (full_vm[p] + dv[qp]).clamp(0.75, 1.25);
                            let (sin, cos) = full_theta[p].sin_cos();
                            state.v_m[p] = vm;
                            state.v[p] = Complex64::new(vm * cos, vm * sin);
                            state.inv_vmag[p] = 1.0 / vm;
                        }
                    }
                }
            }
        }
    }

    // Warm-start condensed 1-port internal voltages to match their host bus's DC angle.
    {
        let mut q = world.query::<(&TerminalUnitSpec, &mut TerminalUnitState)>();
        for (spec, mut st) in q.iter_mut(world) {
            if spec.host_perm_s < n_host {
                let va = full_theta[spec.host_perm_s];
                let vm = st.v_m.max(1e-4);
                let (sin, cos) = va.sin_cos();
                st.v_a = va;
                st.v_g = Complex64::new(vm * cos, vm * sin);
            }
        }
    }
    {
        let mut q = world.query::<(&PowerPort, &VscConverter, &mut VscState)>();
        for (port, conv, mut st) in q.iter_mut(world) {
            if conv.in_service && port.bus < n_host {
                let va = full_theta[port.bus];
                let vm = st.v_c.norm().max(0.5);
                let (sin, cos) = va.sin_cos();
                st.v_c = Complex64::new(vm * cos, vm * sin);
            }
        }
    }
}

/// Solve `B * X = B_rhs` for `nrhs` dense columns using a clean sparse solver `S`.
fn solve_dc_multi_rhs<S: Solve + Default>(
    coo: &CooMatrix<f64>,
    rhs_cols: &mut [Vec<f64>],
) -> Result<(), String> {
    let n = coo.nrows();
    if n == 0 || rhs_cols.is_empty() {
        return Ok(());
    }
    let csc = CscMatrix::from(coo);
    let mut ap: Vec<usize> = csc.col_offsets().to_vec();
    let mut ai: Vec<usize> = csc.row_indices().to_vec();
    let mut ax: Vec<f64> = csc.values().to_vec();

    let mut solver = S::default();
    solver
        .solve(&mut ap, &mut ai, &mut ax, &mut rhs_cols[0], n)
        .map_err(|e| format!("DC initialization linear solve failed: {e}"))?;
    for col in rhs_cols.iter_mut().skip(1) {
        solver
            .resolve(col)
            .map_err(|e| format!("DC initialization multi-RHS resolve failed: {e}"))?;
    }
    Ok(())
}

/// Collect child `(slot -> (child_perm, b_tie, phi_parent_to_child))` from child's `TieBoundaryPort`s.
fn collect_child_tie_dc_params<S: Solve + Default + Send + Sync + 'static>(
    child: &mut KronHost<S>,
) -> Vec<(usize, usize, f64, f64)> {
    let world = child.world_mut();
    let mut q = world.query::<&TieBoundaryPort>();
    let mut out = Vec::new();
    for tp in q.iter(world) {
        let (b, phi) = extract_dc_branch_b_phi(tp.adm.y_sg, tp.adm.y_gs);
        out.push((tp.slot, tp.child_perm, b, phi));
    }
    out.sort_by_key(|x| x.0);
    out
}

/// Bottom-up recursive DC condensation for one host.
fn dc_condense_recursive<S: Solve + Default + Send + Sync + 'static>(
    host: &mut KronHost<S>,
    parent_active_ties: &[(usize, usize, f64, f64)], // (slot, parent_perm, b, phi_p2c)
    child_tie_perms: &[(usize, f64, f64)],           // (child_perm, b, phi_p2c)
) -> Result<ChildDcCondensed, String> {
    host.ensure_compiled()?;

    // Drain any pending `TieLineCommandPipe` commands on this host before inspecting `in_service`!
    if let Some(mut pipe) = host.world_mut().get_resource_mut::<TieLineCommandPipe>()
        && !pipe.is_empty()
    {
        let cmds: Vec<TieLineCommand> = pipe.queue.drain(..).collect();
        let world = host.world_mut();
        let mut q = world.query::<(&mut TieLinePorts, &mut SubdomainHost<S>)>();
        for (mut ties, mut sub) in q.iter_mut(world) {
            for &cmd in &cmds {
                match cmd {
                    TieLineCommand::SetInService { tie_id, in_service } => {
                        let mut matched = false;
                        for tie in &mut ties.ties {
                            if tie.tie_id == tie_id {
                                tie.in_service = in_service;
                                matched = true;
                            }
                        }
                        if !matched {
                            sub.child.push_tie_line_command(cmd);
                        }
                    }
                }
            }
        }
    }

    // 1. Collect all attached child subdomains in deterministic Entity order and condense them first.
    let child_entities: Vec<Entity> = {
        let world = host.world_mut();
        let mut q = world.query_filtered::<Entity, With<SubdomainHost<S>>>();
        let mut ents: Vec<Entity> = q.iter(world).collect();
        ents.sort();
        ents
    };

    let mut grandchildren: Vec<(Entity, ChildDcCondensed)> =
        Vec::with_capacity(child_entities.len());
    for ent in child_entities {
        let ties_parent: Vec<ParentTiePort> = {
            let world = host.world();
            world
                .get::<TieLinePorts>(ent)
                .map(|t| t.ties.clone())
                .unwrap_or_default()
        };
        let mut sub_opt = host.world_mut().entity_mut(ent).take::<SubdomainHost<S>>();
        let Some(mut sub) = sub_opt.take() else {
            continue;
        };

        let res = (|| -> Result<ChildDcCondensed, String> {
            sub.child.ensure_compiled()?;
            let child_ports = collect_child_tie_dc_params(&mut sub.child);
            let mut active_p = Vec::new();
            let mut active_c = Vec::new();
            for pt in &ties_parent {
                if !pt.in_service {
                    continue;
                }
                if let Some(&(_, c_perm, b, phi)) = child_ports.iter().find(|x| x.0 == pt.slot)
                    && b > 0.0
                {
                    active_p.push((pt.slot, pt.parent_perm, b, phi));
                    active_c.push((c_perm, b, phi));
                }
            }
            if active_p.is_empty() {
                // Islanded child subdomain: solve independently if energized, skip if passive blackout.
                if sub.child.has_internal_angle_ref_recursive() {
                    sub.child.dc_initialize()?;
                }
                return Ok(ChildDcCondensed {
                    active_ties: Vec::new(),
                    n_child_unknown: 0,
                    child_perm_to_dc: Vec::new(),
                    child_pinned_theta: Vec::new(),
                    theta_0: Vec::new(),
                    psi_cols: Vec::new(),
                    grandchildren: Vec::new(),
                    b_schur: Vec::new(),
                    p_schur_rhs: Vec::new(),
                    solved_as_island: true,
                });
            }
            dc_condense_recursive(&mut sub.child, &active_p, &active_c)
        })();

        host.world_mut().entity_mut(ent).insert(sub);
        grandchildren.push((ent, res?));
    }

    // 2. Assemble local DC Laplacian + stamp condensed grandchild DC Schur complements.
    //    Try signed susceptance first (exact on negative-X 3W legs / series capacitors);
    //    if singular, automatically fall back to strictly positive `|Y|` SPD Laplacian.
    let allow_loss_balance = grandchildren.is_empty() && child_tie_perms.is_empty();
    let mut build_and_solve =
        |signed_b: bool| -> Result<(usize, Vec<usize>, Vec<f64>, Vec<Vec<f64>>), String> {
            let (n_unknown, perm_to_dc, pinned_theta, mut coo, mut rhs) =
                assemble_local_dc_system(host, child_tie_perms, signed_b, allow_loss_balance);

            for (_, gc) in &grandchildren {
                if gc.solved_as_island || gc.active_ties.is_empty() {
                    continue;
                }
                let b_act = gc.active_ties.len();
                for r in 0..b_act {
                    let p_r = gc.active_ties[r].1;
                    let ur = perm_to_dc[p_r];
                    if ur == usize::MAX {
                        continue;
                    }
                    rhs[ur] += gc.p_schur_rhs[r];
                    for q in 0..b_act {
                        let val = gc.b_schur[r * b_act + q];
                        if val.abs() <= 1e-15 {
                            continue;
                        }
                        let p_q = gc.active_ties[q].1;
                        let uq = perm_to_dc[p_q];
                        if uq != usize::MAX {
                            coo.push(ur, uq, val);
                        } else {
                            rhs[ur] -= val * pinned_theta[p_q];
                        }
                    }
                }
            }

            // 3. Solve `(1 + b_parent_act)` RHS columns: column 0 = theta_0, columns 1.. = tie sensitivities.
            let b_p = parent_active_ties.len();
            let mut rhs_cols = Vec::with_capacity(1 + b_p);
            rhs_cols.push(rhs);
            for &(c_perm, b_tie, _) in child_tie_perms {
                let mut col = vec![0.0_f64; n_unknown];
                if c_perm < perm_to_dc.len() {
                    let u = perm_to_dc[c_perm];
                    if u != usize::MAX {
                        col[u] += b_tie;
                    }
                }
                rhs_cols.push(col);
            }
            solve_dc_multi_rhs::<S>(&coo, &mut rhs_cols)?;
            Ok((n_unknown, perm_to_dc, pinned_theta, rhs_cols))
        };

    let (n_unknown, perm_to_dc, pinned_theta, mut rhs_cols) = match build_and_solve(true) {
        Ok(v) => v,
        Err(_) => build_and_solve(false)?,
    };
    let b_p = parent_active_ties.len();

    let theta_0 = rhs_cols.remove(0);
    let psi_cols = rhs_cols;

    // 4. Project exact DC Schur complement onto parent tie buses (if this host is a child).
    let mut b_schur = vec![0.0_f64; b_p * b_p];
    let mut p_schur_rhs = vec![0.0_f64; b_p];
    for r in 0..b_p {
        let (c_perm_r, b_r, phi_r) = child_tie_perms[r];
        let theta_c0 = if c_perm_r < perm_to_dc.len() && perm_to_dc[c_perm_r] != usize::MAX {
            theta_0[perm_to_dc[c_perm_r]]
        } else if c_perm_r < pinned_theta.len() {
            pinned_theta[c_perm_r]
        } else {
            0.0
        };
        p_schur_rhs[r] = b_r * (theta_c0 + phi_r);
        for q in 0..b_p {
            let psi_rq = if c_perm_r < perm_to_dc.len() && perm_to_dc[c_perm_r] != usize::MAX {
                psi_cols[q][perm_to_dc[c_perm_r]]
            } else {
                0.0
            };
            let diag = if r == q { b_r } else { 0.0 };
            b_schur[r * b_p + q] = diag - b_r * psi_rq;
        }
    }

    Ok(ChildDcCondensed {
        active_ties: parent_active_ties.to_vec(),
        n_child_unknown: n_unknown,
        child_perm_to_dc: perm_to_dc,
        child_pinned_theta: pinned_theta,
        theta_0,
        psi_cols,
        grandchildren,
        b_schur,
        p_schur_rhs,
        solved_as_island: false,
    })
}

/// Top-down recursive DC angle recovery across the host tree.
fn dc_recover_recursive<S: Solve + Default + Send + Sync + 'static>(
    host: &mut KronHost<S>,
    node: &ChildDcCondensed,
    parent_full_theta: Option<&[f64]>,
) {
    if node.solved_as_island {
        return;
    }
    let mut theta_dc = node.theta_0.clone();
    if let Some(p_theta) = parent_full_theta {
        for (q, &(_, parent_perm, _, _)) in node.active_ties.iter().enumerate() {
            let th_p = p_theta.get(parent_perm).copied().unwrap_or(0.0);
            if th_p != 0.0 {
                let psi = &node.psi_cols[q];
                for i in 0..node.n_child_unknown {
                    theta_dc[i] += psi[i] * th_p;
                }
            }
        }
    }

    apply_dc_angles_to_host(
        host,
        &node.child_perm_to_dc,
        &node.child_pinned_theta,
        &theta_dc,
        node.grandchildren.is_empty() && parent_full_theta.is_none(),
    );

    if node.grandchildren.is_empty() {
        return;
    }
    let full_theta: Vec<f64> = host.state().v_a.clone();
    for (ent, gc) in &node.grandchildren {
        if gc.solved_as_island {
            continue;
        }
        let mut sub_opt = host.world_mut().entity_mut(*ent).take::<SubdomainHost<S>>();
        if let Some(mut sub) = sub_opt.take() {
            dc_recover_recursive(&mut sub.child, gc, Some(&full_theta));
            host.world_mut().entity_mut(*ent).insert(sub);
        }
    }
}

impl<S: Solve + Default + Send + Sync + 'static> KronHost<S> {
    /// Run pure-matrix, element-agnostic, recursive DC power-flow initialization across this host
    /// and all attached [`SubdomainHost`] descendants.
    ///
    /// - Preserves each bus's voltage magnitude `|V_m|` while replacing angles `theta` with the exact
    ///   DC solution (automatically handling 150-deg Yd5 transformers, 0-Slack GFM droop references,
    ///   and multi-level subgrid hierarchies).
    /// - Warm-starts condensed 1-port device internal phase angles (`GsuPlant`, `Vsc`) to match their
    ///   host bus DC angle.
    pub fn dc_initialize(&mut self) -> Result<(), String> {
        let root_node = dc_condense_recursive(self, &[], &[])?;
        dc_recover_recursive(self, &root_node, None);
        Ok(())
    }
}
