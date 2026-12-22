//! Pure-matrix `SolverUpdate` and host-step `SolverPost` engine.
//!
//! Completely agnostic to physical devices, plant topologies, RVC groups, VPPs, or CPF.
//! Reads strictly `HostGrid`, `HostState`, `PortStampTable`, and `BorderTable`.

use std::marker::PhantomData;
use std::time::Instant;

use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex64;

use crate::{
    basic::{
        jacobian_operator::{JacobianBlock, JacobianOperator},
        solver::{DefaultSolver, Solve},
    },
    qlim::kernels::{SchurFactor, solve_dense_schur},
};

use super::{
    contract::{
        BorderTable, CompileSet, CustomBorderRegistry, DofOwnershipTable, HostGrid,
        HostSolveOptions, HostState, HostTimings, PortStamp, PortStampTable, PostSet, PowerPort,
        PreSet, SolveMode, SolverCompile, SolverPost, SolverPre, SolverRollback,
        SolverSaveCheckpoint, SolverUpdate, SolverValidate, ValidateSet,
    },
    math::{DenseCols, row_q_pair},
};

/// Pure-matrix linear algebra workspace held as a `Resource` inside the host `World`.
#[derive(Resource)]
pub struct MatrixWorkspace<S: Solve + Send + Sync + 'static = DefaultSolver> {
    pub col_ptrs: Vec<usize>,
    pub row_indices: Vec<usize>,
    pub j_values: Vec<f64>,
    pub solver: S,
    pub symbolic_ready: bool,
    pub factorizations: usize,
    pub resolves: usize,
    pub symbolic_builds: usize,
    pub k_max: usize,
    pub timings: HostTimings,
    schur_u_cols: Vec<Vec<(usize, f64)>>,
    schur_w_rows: Vec<Vec<(usize, f64)>>,
    schur_z_buf: Vec<f64>,
    rhs_buf: Vec<f64>,
}

impl<S: Solve + Default + Send + Sync + 'static> MatrixWorkspace<S> {
    pub fn from_grid(grid: &HostGrid) -> Self {
        let nnz = grid.j_pat.j_row_indices.len();
        let n_state = grid.n_state();
        Self {
            col_ptrs: grid.j_pat.j_col_ptrs.clone(),
            row_indices: grid.j_pat.j_row_indices.clone(),
            j_values: vec![0.0; nnz],
            solver: S::default(),
            symbolic_ready: false,
            factorizations: 0,
            resolves: 0,
            symbolic_builds: 0,
            k_max: 0,
            timings: HostTimings::default(),
            schur_u_cols: Vec::new(),
            schur_w_rows: Vec::new(),
            schur_z_buf: Vec::new(),
            rhs_buf: vec![0.0; n_state],
        }
    }

    pub fn reset_solver(&mut self) {
        self.solver.reset();
        self.symbolic_ready = false;
        self.symbolic_builds = 0;
    }

    pub fn reset_run_stats(&mut self) {
        self.factorizations = 0;
        self.resolves = 0;
        self.k_max = 0;
        self.timings = HostTimings::default();
    }

    /// Factor `J_host` (building symbolic analysis exactly once across workspace lifetime)
    /// and simultaneously solve `J_host * rhs_and_out = rhs_and_out` in-place.
    pub fn factor_and_solve(
        &mut self,
        n_state: usize,
        rhs_and_out: &mut [f64],
    ) -> Result<(), String> {
        if n_state == 0 {
            if !self.symbolic_ready {
                self.symbolic_ready = true;
                self.symbolic_builds += 1;
            }
            return Ok(());
        }
        let t_fac = Instant::now();
        self.solver
            .solve(
                &mut self.col_ptrs,
                &mut self.row_indices,
                &mut self.j_values,
                rhs_and_out,
                n_state,
            )
            .map_err(|e| format!("KLU factor+solve failed: {e}"))?;
        self.timings.factor += t_fac.elapsed();
        if !self.symbolic_ready {
            self.symbolic_ready = true;
            self.symbolic_builds += 1;
        }
        self.factorizations += 1;
        Ok(())
    }

    /// Resolve `J_host * x = rhs` in-place using the current factor.
    pub fn resolve_single(&mut self, rhs_and_out: &mut [f64]) -> Result<(), String> {
        let t_res = Instant::now();
        self.solver
            .resolve(rhs_and_out)
            .map_err(|e| format!("KLU resolve failed: {e}"))?;
        self.timings.resolve += t_res.elapsed();
        self.resolves += 1;
        Ok(())
    }

    /// Resolve a column-major multi-RHS block `J_host * X = B` in-place (`n_state x nrhs`).
    pub fn resolve_block(
        &mut self,
        n_state: usize,
        buf: &mut [f64],
        nrhs: usize,
        strip_width: usize,
    ) -> Result<(), String> {
        if nrhs == 0 || n_state == 0 {
            return Ok(());
        }
        let t_res = Instant::now();
        let active = &mut buf[..n_state * nrhs];
        for chunk in active.chunks_mut(n_state * strip_width.max(1)) {
            let cols = chunk.len() / n_state;
            self.solver
                .resolve_multi(chunk, cols)
                .map_err(|e| format!("KLU multi-RHS resolve failed: {e}"))?;
        }
        self.timings.resolve += t_res.elapsed();
        self.resolves += nrhs;
        Ok(())
    }

    /// Solve the pure-matrix bordered system:
    /// ```text
    /// [ J_host   U ] [ dx_0 ] = [ rhs_0 ]
    /// [ W        C ] [ du   ]   [ rhs_u ]
    /// ```
    /// On entry, `dx_0` holds `J_host^{-1} rhs_0` and `rhs_u` holds the border RHS (`-phi` in Newton mode).
    /// On exit, `dx_0` is updated in-place to the final host step and `du` is returned.
    pub fn solve_border_schur(
        &mut self,
        n_state: usize,
        border: &BorderTable,
        rhs_u: &[f64],
        opts: &HostSolveOptions,
        dx_0: &mut [f64],
    ) -> Result<(Vec<f64>, bool), String> {
        let k = border.len();
        self.k_max = self.k_max.max(k);
        if k == 0 {
            return Ok((Vec::new(), false));
        }

        let ports = border.ports();
        let mut c_mat = DMatrix::<f64>::zeros(k, k);
        for (i, port) in ports.iter().enumerate() {
            for &(col, val) in &port.c_row {
                c_mat[(i, col)] += val;
            }
        }

        // Fast path: fused single-pass Wavefront Schur inside KLU.
        if opts.use_fused_schur && n_state >= 300 && k >= 4 {
            if self.schur_u_cols.len() < k {
                self.schur_u_cols.resize_with(k, Vec::new);
            }
            if self.schur_w_rows.len() < k {
                self.schur_w_rows.resize_with(k, Vec::new);
            }
            for (i, port) in ports.iter().enumerate() {
                self.schur_u_cols[i].clear();
                self.schur_u_cols[i].extend_from_slice(&port.u_col);
                self.schur_w_rows[i].clear();
                self.schur_w_rows[i].extend_from_slice(&port.w_row);
            }

            let t_res = Instant::now();
            let fused_ok = self.solver.factor_schur_fused(
                n_state,
                &self.schur_u_cols[..k],
                &self.schur_w_rows[..k],
                c_mat.as_mut_slice(),
            );
            if fused_ok {
                self.timings.resolve += t_res.elapsed();
                self.resolves += 1;

                let t_sch = Instant::now();
                let mut schur_rhs = DVector::<f64>::zeros(k);
                for (i, port) in ports.iter().enumerate() {
                    let w_dot_d0: f64 = port.w_row.iter().map(|&(col, val)| val * dx_0[col]).sum();
                    schur_rhs[i] = rhs_u[i] - w_dot_d0;
                }
                let Some((du, used_fallback)) =
                    solve_dense_schur(&c_mat, &schur_rhs, opts.schur_damping)
                else {
                    self.timings.schur += t_sch.elapsed();
                    return Err("BorderTable fused Schur complement solve failed".into());
                };
                self.solver
                    .backsolve_schur_fused(n_state, du.as_slice(), dx_0);
                self.timings.schur += t_sch.elapsed();
                return Ok((du.iter().copied().collect(), used_fallback));
            }
        }

        // 0-DOF fixed-voltage host (`n_state == 0`): solve pure `C * du = rhs_u` directly.
        if n_state == 0 {
            let t_sch = Instant::now();
            let schur_rhs = DVector::from_column_slice(rhs_u);
            let Some((du, used_fallback)) =
                solve_dense_schur(&c_mat, &schur_rhs, opts.schur_damping)
            else {
                self.timings.schur += t_sch.elapsed();
                return Err("BorderTable dense Schur complement solve failed (n_state=0)".into());
            };
            self.timings.schur += t_sch.elapsed();
            return Ok((du.iter().copied().collect(), used_fallback));
        }

        // General blocked multi-RHS Schur fallback (exact for all n_state and k >= 1).
        let needed = n_state * k;
        if self.schur_z_buf.len() < needed {
            self.schur_z_buf.resize(needed, 0.0);
        }
        let mut col_slot: Vec<Option<usize>> = vec![None; k];
        let mut n_nz_cols = 0usize;
        for (j, port) in ports.iter().enumerate() {
            if port.u_col.is_empty() {
                continue;
            }
            let off = n_nz_cols * n_state;
            let col_slice = &mut self.schur_z_buf[off..off + n_state];
            col_slice.fill(0.0);
            for &(row, val) in &port.u_col {
                col_slice[row] += val;
            }
            col_slot[j] = Some(n_nz_cols);
            n_nz_cols += 1;
        }

        if n_nz_cols > 0 {
            let strip_b = opts.strip_width(n_state);
            let t_res = Instant::now();
            let batch = &mut self.schur_z_buf[..n_state * n_nz_cols];
            for chunk in batch.chunks_mut(n_state * strip_b) {
                self.solver
                    .resolve_multi(chunk, chunk.len() / n_state)
                    .map_err(|e| format!("BorderTable multi-RHS resolve failed: {e}"))?;
            }
            self.timings.resolve += t_res.elapsed();
            self.resolves += n_nz_cols;
        }

        let t_sch = Instant::now();
        let mut schur_rhs = DVector::<f64>::zeros(k);
        for (i, port) in ports.iter().enumerate() {
            let w_dot_d0: f64 = port.w_row.iter().map(|&(col, val)| val * dx_0[col]).sum();
            schur_rhs[i] = rhs_u[i] - w_dot_d0;
            for (j, slot) in col_slot.iter().enumerate() {
                if let Some(s_idx) = *slot {
                    let z_col = &self.schur_z_buf[s_idx * n_state..(s_idx + 1) * n_state];
                    let w_dot_z: f64 = port.w_row.iter().map(|&(col, val)| val * z_col[col]).sum();
                    c_mat[(i, j)] -= w_dot_z;
                }
            }
        }

        let Some((du, used_fallback)) = solve_dense_schur(&c_mat, &schur_rhs, opts.schur_damping)
        else {
            self.timings.schur += t_sch.elapsed();
            return Err("BorderTable dense Schur complement solve failed".into());
        };
        for (j, slot) in col_slot.iter().enumerate() {
            let du_j = du[j];
            if du_j == 0.0 {
                continue;
            }
            if let Some(s_idx) = *slot {
                let z_col = &self.schur_z_buf[s_idx * n_state..(s_idx + 1) * n_state];
                for r in 0..n_state {
                    dx_0[r] -= du_j * z_col[r];
                }
            }
        }
        self.timings.schur += t_sch.elapsed();
        Ok((du.iter().copied().collect(), used_fallback))
    }

    /// Solve a multi-RHS block through the bordered system `[J_host, U; W, C] [X; Y] = [R_0; R_u]`,
    /// reusing the already-factored `J_host` and factoring the `k x k` Schur complement ONCE.
    ///
    /// - `skip_col0_host_solve`: if `true`, column 0 of `rhs_0` already holds `J_host^{-1} R_0[:, 0]`.
    /// - Updates `rhs_0` (`n_state x n_cols`) and `rhs_u` (`k x n_cols`) in-place with a shared Schur factor.
    pub fn solve_bordered_multi_rhs(
        &mut self,
        n_state: usize,
        border: &BorderTable,
        opts: &HostSolveOptions,
        skip_col0_host_solve: bool,
        rhs_0: &mut DenseCols,
        rhs_u: &mut DenseCols,
    ) -> Result<(), String> {
        self.solve_bordered_block(
            n_state,
            border,
            opts,
            skip_col0_host_solve,
            rhs_0,
            rhs_u,
            Some(opts.schur_damping),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_bordered_block(
        &mut self,
        n_state: usize,
        border: &BorderTable,
        opts: &HostSolveOptions,
        skip_col0_host_solve: bool,
        rhs_0: &mut DenseCols,
        rhs_u: &mut DenseCols,
        fallback: Option<f64>,
    ) -> Result<(), String> {
        let n_cols = rhs_0.n_cols();
        if n_cols == 0 {
            return Ok(());
        }
        let strip = opts.strip_width(n_state);
        let start_col = usize::from(skip_col0_host_solve);
        if n_cols > start_col {
            self.resolve_block(
                n_state,
                rhs_0.cols_from_mut(start_col),
                n_cols - start_col,
                strip,
            )?;
        }

        let k = border.len();
        if k == 0 {
            return Ok(());
        }

        // Factor the k x k dense Schur complement S = C - W J_host^{-1} U once for all `n_cols`.
        let ports = border.ports();
        let mut s_mat = DMatrix::<f64>::zeros(k, k);
        for (i, port) in ports.iter().enumerate() {
            for &(c, val) in &port.c_row {
                s_mat[(i, c)] += val;
            }
        }
        if n_state > 0 {
            let needed_z = n_state * k;
            if self.schur_z_buf.len() < needed_z {
                self.schur_z_buf.resize(needed_z, 0.0);
            }
            self.schur_z_buf[..needed_z].fill(0.0);
            for (j, port) in ports.iter().enumerate() {
                let off = j * n_state;
                for &(row, val) in &port.u_col {
                    self.schur_z_buf[off + row] += val;
                }
            }
            let t_res = Instant::now();
            for chunk in self.schur_z_buf[..needed_z].chunks_mut(n_state * strip.max(1)) {
                self.solver
                    .resolve_multi(chunk, chunk.len() / n_state)
                    .map_err(|e| format!("multi-RHS bordered U resolve failed: {e}"))?;
            }
            self.timings.resolve += t_res.elapsed();
            self.resolves += k;

            for (i, port) in ports.iter().enumerate() {
                for j in 0..k {
                    let z_col = &self.schur_z_buf[j * n_state..(j + 1) * n_state];
                    let w_dot_z: f64 = port.w_row.iter().map(|&(col, val)| val * z_col[col]).sum();
                    s_mat[(i, j)] -= w_dot_z;
                }
            }
        }

        let mut schur_rhs = DVector::<f64>::zeros(k);
        let factor = SchurFactor::factor(&s_mat, fallback)
            .ok_or_else(|| format!("multi-RHS dense Schur factorization failed (k={k})"))?;
        for col_idx in 0..n_cols {
            let x_col = rhs_0.col_mut(col_idx);
            let u_col = rhs_u.col_mut(col_idx);
            for (i, port) in ports.iter().enumerate() {
                let w_dot_x: f64 = if n_state > 0 {
                    port.w_row.iter().map(|&(c, val)| val * x_col[c]).sum()
                } else {
                    0.0
                };
                schur_rhs[i] = u_col[i] - w_dot_x;
            }
            let Some(du_sol) = factor.solve(&schur_rhs) else {
                return Err(format!("multi-RHS dense Schur solve failed (k={k})"));
            };
            u_col.copy_from_slice(du_sol.as_slice());
            if n_state > 0 {
                for j in 0..k {
                    let du_j = du_sol[j];
                    if du_j == 0.0 {
                        continue;
                    }
                    let z_col = &self.schur_z_buf[j * n_state..(j + 1) * n_state];
                    for r in 0..n_state {
                        x_col[r] -= du_j * z_col[r];
                    }
                }
            }
        }
        Ok(())
    }
}

/// Compute `s_calc_grid = V * (Y_host * V)^*` using the repo's fused CSC matvec kernel
/// with zero `hypot`/`atan2` calls (`v_m`, `v_a`, `inv_vmag` stay cached on [`HostState`]).
pub fn compute_grid_power_and_inv_vmag(grid: &HostGrid, state: &mut HostState) {
    crate::basic::newtonpf::csc_matvec_and_scalc(
        grid.y_host.col_offsets(),
        grid.y_host.row_indices(),
        grid.y_host.values(),
        &state.v,
        &mut state.ibus,
        &mut state.s_calc_grid,
    );
}

/// Form `s_calc_total = s_calc_grid + PortStampTable.s_port`, assemble host mismatch `f0`
/// (applying `PortStampTable.df` and `kappa * rq_eff`), and compute total `max_mismatch`.
pub fn assemble_host_residual(
    grid: &HostGrid,
    ports: &PortStampTable,
    border: &BorderTable,
    state: &mut HostState,
) -> f64 {
    let npq = grid.npq;
    let n_active = grid.n_active();
    let alpha = state.loading_alpha;

    state.s_calc_total.copy_from_slice(&state.s_calc_grid);
    for e in &ports.entries {
        state.s_calc_total[e.host_perm_s] += e.s_port;
    }

    let mut max_mis = state.extra_mismatch;
    for i in 0..n_active {
        let s_inj = grid.effective_s_inj(i, alpha);
        let fp = state.s_calc_total[i].re - s_inj.re;
        state.f0[i] = fp;
        if i < npq {
            let fq = state.s_calc_total[i].im - s_inj.im;
            state.f0[n_active + i] = fq;
        }
    }

    // Apply condensed 1-port residual increments `df` and zero-fill-in row-P_s elimination.
    for e in &ports.entries {
        let s = e.host_perm_s;
        if s >= n_active {
            continue;
        }
        state.f0[s] += e.df[0];
        if s < npq {
            state.f0[n_active + s] += e.df[1];
        }
        if e.kappa != 0.0 {
            state.f0[s] -= e.kappa * e.rq_eff;
            max_mis = max_mis.max(e.rq_eff.abs());
        }
    }

    for &v in &state.f0 {
        max_mis = max_mis.max(v.abs());
    }
    for p in border.ports() {
        max_mis = max_mis.max(p.phi.abs());
    }

    state.max_mismatch = max_mis;
    max_mis
}

/// Pure-matrix `J_host` assembly into any containing CSC matrix via [`JacobianBlock`]:
/// 1. `JacobianOperator::fill` on pure transmission `grid.y_host`;
/// 2. O(|ports|) `2 x 2` diagonal stiffness stamping from `PortStampTable`;
/// 3. Zero-fill-in row-`P_s` elimination for any port with `kappa != 0.0`.
pub(crate) fn assemble_host_jacobian_into(
    grid: &HostGrid,
    ports: &PortStampTable,
    state: &HostState,
    block: JacobianBlock<'_>,
    j_values: &mut [f64],
) {
    if grid.n_state() == 0 {
        return;
    }
    let npq = grid.npq;
    let npv = grid.npv;
    let n_active = npq + npv;
    let j_pat = &grid.j_pat;

    let op = JacobianOperator {
        ybus: &grid.y_host,
        v: &state.v,
        inv_vmag: &state.inv_vmag,
        scalc: &state.s_calc_grid,
        pq_ends: &j_pat.pq_ends,
        active_ends: &j_pat.active_ends,
        diag_ptrs: &j_pat.diag_ptrs,
        mirror: &grid.mirror,
        npq,
        npv,
    };
    op.fill::<false, false>(block, j_values);

    if ports.is_empty() {
        return;
    }

    let y_cp = grid.y_host.col_offsets();
    let y_ri = grid.y_host.row_indices();
    let y_val = grid.y_host.values();

    // 1. Stamp 2x2 diagonal tangent stiffness blocks from Channel A.
    for e in &ports.entries {
        let s = e.host_perm_s;
        if s >= n_active {
            continue;
        }
        let d_off = j_pat.diag_ptrs[s] - y_cp[s];
        let c0 = block.start(s);
        let active_s = j_pat.active_ends[s];
        j_values[c0 + d_off] += e.dj[0][0];
        if s < npq {
            j_values[c0 + active_s + d_off] += e.dj[1][0];
            let c1 = block.start(n_active + s);
            j_values[c1 + d_off] += e.dj[0][1];
            j_values[c1 + active_s + d_off] += e.dj[1][1];
        }
    }

    // 2. Zero-fill-in row-P_s elimination for ports with kappa != 0.
    for e in &ports.entries {
        let kappa = e.kappa;
        if kappa == 0.0 {
            continue;
        }
        let s = e.host_perm_s;
        if s >= n_active {
            continue;
        }
        let start = y_cp[s];
        let pq_s = j_pat.pq_ends[s];
        let active_s = j_pat.active_ends[s];
        let ek = state.v[s].re;
        let fk = -state.v[s].im;

        for t in 0..pq_s {
            let p = start + t;
            let j = y_ri[p];
            let q = grid.mirror[p];
            let (j11, j21) = row_q_pair(y_val[q], ek, fk, state.v[j]);
            let t_in_j = q - y_cp[j];
            j_values[block.start(j) + t_in_j] -= kappa * j21;
            j_values[block.start(n_active + j) + t_in_j] -= kappa * (j11 * state.inv_vmag[j]);
        }
        for t in pq_s..active_s {
            let p = start + t;
            let j = y_ri[p];
            let q = grid.mirror[p];
            let (_, j21) = row_q_pair(y_val[q], ek, fk, state.v[j]);
            let mut dq_dtheta = j21;
            if j == s {
                dq_dtheta += state.s_calc_grid[s].re + e.dj[1][0];
            }
            let t_in_j = q - y_cp[j];
            j_values[block.start(j) + t_in_j] -= kappa * dq_dtheta;
        }
    }
}

/// Convenience wrapper stamping `J_host` into its own standalone CSC array (`base = 0, prefix = 0`).
pub fn assemble_host_jacobian_pure(
    grid: &HostGrid,
    ports: &PortStampTable,
    state: &HostState,
    j_values: &mut [f64],
) {
    let block = JacobianBlock {
        column_starts: &grid.j_pat.j_col_ptrs,
        base: 0,
        prefix: 0,
    };
    assemble_host_jacobian_into(grid, ports, state, block, j_values);
}

/// `SolverUpdate` system: assemble `J_host`, refactorize KLU, solve `dx_0` and `du`.
pub fn host_matrix_update_system<S: Solve + Default + Send + Sync + 'static>(
    grid: Res<HostGrid>,
    ports: Res<PortStampTable>,
    border: Res<BorderTable>,
    opts: Res<HostSolveOptions>,
    mut state: ResMut<HostState>,
    mut ws: ResMut<MatrixWorkspace<S>>,
) {
    if state.last_error.is_some() {
        return;
    }
    state.schur_fallback_used = false;

    let n_state = grid.n_state();
    let t_asm = Instant::now();
    assemble_host_jacobian_pure(&grid, &ports, &state, &mut ws.j_values);
    ws.timings.assemble += t_asm.elapsed();

    // Prepare host RHS according to solve mode.
    match state.mode {
        SolveMode::Newton | SolveMode::Condense => {
            for r in 0..n_state {
                ws.rhs_buf[r] = -state.f0[r];
            }
        }
        SolveMode::Tangent => {
            // Tangent RHS = -dF/dalpha = +s_dir_pu - PortStampTable.db (adjusted by kappa if active).
            ws.rhs_buf.fill(0.0);
            let n_active = grid.n_active();
            let npq = grid.npq;
            for i in 0..n_active {
                ws.rhs_buf[i] = grid.s_dir_pu[i].re;
                if i < npq {
                    ws.rhs_buf[n_active + i] = grid.s_dir_pu[i].im;
                }
            }
            for e in &ports.entries {
                let s = e.host_perm_s;
                if s >= n_active {
                    continue;
                }
                ws.rhs_buf[s] -= e.db[0];
                if s < npq {
                    ws.rhs_buf[n_active + s] -= e.db[1];
                }
                if e.kappa != 0.0 {
                    // For row_Ps - kappa * row_Qs: rhs_P_eff = rhs_P - kappa * (s_dir_Q - db_Q).
                    let rhs_q_s = grid.s_dir_pu[s].im - e.db[1];
                    ws.rhs_buf[s] -= e.kappa * rhs_q_s;
                }
            }
        }
    }

    let mut dx = std::mem::take(&mut ws.rhs_buf);
    if let Err(err) = ws.factor_and_solve(n_state, &mut dx) {
        ws.rhs_buf = dx;
        state.last_error = Some(err);
        return;
    }

    if state.mode == SolveMode::Condense {
        state.dx_0.copy_from_slice(&dx);
        ws.rhs_buf = dx;
        return;
    }

    if !border.is_empty() {
        let k = border.len();
        let rhs_u: Vec<f64> = match state.mode {
            SolveMode::Newton => border.ports().iter().map(|p| -p.phi).collect(),
            SolveMode::Tangent => border.ports().iter().map(|p| -p.b_u).collect(),
            SolveMode::Condense => vec![0.0; k],
        };
        match ws.solve_border_schur(n_state, &border, &rhs_u, &opts, &mut dx) {
            Ok((du, fallback)) => {
                state.du = du;
                state.schur_fallback_used = fallback;
            }
            Err(err) => {
                ws.rhs_buf = dx;
                state.last_error = Some(err);
                return;
            }
        }
    } else {
        state.du.clear();
    }

    state.dx_0.copy_from_slice(&dx);
    ws.rhs_buf = dx;
}

/// `SolverPost` system: apply damped Newton step `(dx_0, du)` to cached `(v_m, v_a)`
/// and rebuild `state.v` + `state.inv_vmag` with zero `atan2` / `hypot` calls!
pub fn host_voltage_post_update_system(
    grid: Res<HostGrid>,
    border: Res<BorderTable>,
    mut state: ResMut<HostState>,
) {
    if !state.is_step_apply_mode() {
        return;
    }

    let damp = state.damping;
    let vm_floor = if state.mode == SolveMode::Tangent {
        0.15
    } else {
        1e-4
    };
    let npq = grid.npq;
    let n_active = grid.n_active();
    let s = state.as_mut();

    for i in 0..npq {
        let va = s.v_a[i] + damp * s.dx_0[i];
        let vm = (s.v_m[i] + damp * s.dx_0[n_active + i]).max(vm_floor);
        s.v_a[i] = va;
        s.v_m[i] = vm;
        s.inv_vmag[i] = 1.0 / vm;
        let (sin, cos) = va.sin_cos();
        s.v[i] = Complex64::new(vm * cos, vm * sin);
    }
    let perm_to_vm = border.perm_to_vm_border();
    for i in npq..n_active {
        let va = s.v_a[i] + damp * s.dx_0[i];
        let b_idx = perm_to_vm[i];
        let vm = if b_idx != usize::MAX {
            let new_vm = (s.v_m[i] + damp * s.du[b_idx]).max(vm_floor);
            s.v_m[i] = new_vm;
            s.inv_vmag[i] = 1.0 / new_vm;
            new_vm
        } else {
            s.v_m[i]
        };
        s.v_a[i] = va;
        let (sin, cos) = va.sin_cos();
        s.v[i] = Complex64::new(vm * cos, vm * sin);
    }
    for i in n_active..grid.n_host {
        let b_idx = perm_to_vm[i];
        if b_idx != usize::MAX {
            let new_vm = (s.v_m[i] + damp * s.du[b_idx]).max(vm_floor);
            s.v_m[i] = new_vm;
            s.inv_vmag[i] = 1.0 / new_vm;
            let (sin, cos) = s.v_a[i].sin_cos();
            s.v[i] = Complex64::new(new_vm * cos, new_vm * sin);
        }
    }
    // Native Global: contiguous dynamic buses (`n_static_buses .. n_host`) & external aux states `z[0..n_aux]`.
    let n_static = grid.n_static_buses();
    if grid.n_dyn > 0 && s.dx_dyn.len() == 2 * grid.n_dyn {
        for d in 0..grid.n_dyn {
            let g = n_static + d;
            let va = s.v_a[g] + damp * s.dx_dyn[2 * d];
            let vm = (s.v_m[g] + damp * s.dx_dyn[2 * d + 1]).max(vm_floor);
            s.v_a[g] = va;
            s.v_m[g] = vm;
            s.inv_vmag[g] = 1.0 / vm;
            let (sin, cos) = va.sin_cos();
            s.v[g] = Complex64::new(vm * cos, vm * sin);
        }
    }
    if grid.n_aux > 0 && s.dz.len() == grid.n_aux && s.z.len() == grid.n_aux {
        for a in 0..grid.n_aux {
            s.z[a] += damp * s.dz[a];
        }
    }
}

#[derive(Resource, Default)]
struct HostCoreCheckpoint {
    saved: Option<(Option<u64>, HostState, BorderTable)>,
}

fn host_core_save_checkpoint_system(
    topo: Option<Res<super::constraint_world::ConstraintTopology>>,
    state: Res<HostState>,
    border: Res<BorderTable>,
    mut ckpt: ResMut<HostCoreCheckpoint>,
) {
    let compile_gen = topo.map(|t| t.compile_generation());
    ckpt.saved = Some((compile_gen, state.clone(), border.clone()));
}

fn host_core_rollback_system(
    topo: Option<Res<super::constraint_world::ConstraintTopology>>,
    ckpt: Res<HostCoreCheckpoint>,
    mut state: ResMut<HostState>,
    mut border: ResMut<BorderTable>,
) {
    let Some((saved_gen, ref saved_state, ref saved_border)) = ckpt.saved else {
        return;
    };
    if let (Some(expected), Some(t)) = (saved_gen, topo) {
        assert_eq!(
            t.compile_generation(),
            expected,
            "Checkpoint cannot roll back across a dynamic structural recompilation"
        );
    }
    *border = saved_border.clone();
    *state = saved_state.clone();
    state.mode = SolveMode::Newton;
    state.damping = 1.0;
    state.last_error = None;
    state.force_continue = false;
}

/// Core matrix solver plugin installed automatically by [`super::host::KronHostBuilder`].
pub struct HostMatrixPlugin<S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    _marker: PhantomData<S>,
}

impl<S: Solve + Default + Send + Sync + 'static> Default for HostMatrixPlugin<S> {
    fn default() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

/// Unified host assembly collecting all 1-port element `(PowerPort, PortStamp)` contributions
/// into `PortStampTable` (`PreSet::Condense1Port`).
fn port_stamp_assembly_system(
    query: Query<(&PowerPort, &PortStamp)>,
    mut ports: ResMut<PortStampTable>,
) {
    for (port, stamp) in &query {
        if !stamp.is_zero() {
            ports.accumulate(stamp.into_entry(port.bus));
        }
    }
}

impl<S: Solve + Default + Send + Sync + 'static> Plugin for HostMatrixPlugin<S> {
    fn build(&self, app: &mut App) {
        if !app.world().contains_resource::<DofOwnershipTable>() {
            app.insert_resource(DofOwnershipTable::default());
        }
        app.configure_sets(
            SolverValidate,
            (
                ValidateSet::LocalGates,
                ValidateSet::ClaimDofs,
                ValidateSet::Finalize,
            )
                .chain(),
        );
        app.configure_sets(
            SolverCompile,
            (
                CompileSet::BuildHostGrid,
                CompileSet::BeginBorders,
                CompileSet::ReserveBorders,
                CompileSet::FinalizeBorders,
            )
                .chain(),
        );
        app.add_systems(
            SolverCompile,
            (
                (|mut reg: ResMut<CustomBorderRegistry>, state: Res<HostState>| {
                    if state.last_error.is_none() {
                        reg.begin_frame();
                    }
                })
                .in_set(CompileSet::BeginBorders),
                (|mut reg: ResMut<CustomBorderRegistry>, state: Res<HostState>| {
                    if state.last_error.is_none() {
                        reg.commit_frame();
                    }
                })
                .in_set(CompileSet::FinalizeBorders),
            ),
        );
        app.configure_sets(
            SolverPre,
            (
                PreSet::FlushPluginCommands,
                PreSet::EvalDevices,
                PreSet::Condense1Port,
                PreSet::ActivateQlim,
                PreSet::RegisterVmBorders,
                PreSet::EmitBorders,
                PreSet::EmitDynamicBuses,
                PreSet::EmitOuterBorders,
            )
                .chain(),
        );
        app.configure_sets(
            SolverPost,
            (
                PostSet::ExtractOuterStep,
                PostSet::ComputeDamping,
                PostSet::ApplyUpdates,
            )
                .chain(),
        );
        if !app.world().contains_resource::<HostCoreCheckpoint>() {
            app.insert_resource(HostCoreCheckpoint::default());
        }
        app.add_systems(SolverSaveCheckpoint, host_core_save_checkpoint_system);
        app.add_systems(SolverRollback, host_core_rollback_system);
        app.add_systems(
            SolverPre,
            port_stamp_assembly_system.in_set(PreSet::Condense1Port),
        );
        app.add_systems(SolverUpdate, host_matrix_update_system::<S>);
        app.add_systems(
            SolverPost,
            host_voltage_post_update_system.in_set(PostSet::ApplyUpdates),
        );
    }
}
