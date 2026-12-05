#![allow(non_upper_case_globals)]
#![allow(non_camel_case_types)]
#![allow(non_snake_case)]

use rustpower_klu_sys::*;
pub struct KLUSolver {
    pub common: *mut klu_l_common,
    pub symbolic: *mut klu_l_symbolic,
    pub numeric: *mut klu_l_numeric,
    pub factor_epoch: u64,
    pub schur_ws: MaskedSchurWorkspace,
}

/// Reusable zero-copy workspace for Masked Fused Dual-Sparse Schur:
///   L * Y = D_R^{-1} * P * U_b,   U^T * X = Q^T * W_b,
///   S -= X^T * Y,                 delta_0 -= Q * U^{-1} * (Y * delta_u).
///
/// Symbolic indices of `U^T` (`ut_p`, `ut_col`, `ut_val_off`) and `inv_q` are built ONCE
/// in the cold loop (`factor`), while the hot loop (`refactor`) dereferences KLU's
/// `Numeric->LUbx[0]`, `Udiag`, `Pinv`, and `Rs` in-place via raw pointers with ZERO copies,
/// using a LIFO wavefront slot pool instead of a full `n x 64` dense scratch table.
#[derive(Default)]
pub struct MaskedSchurWorkspace {
    // Cold-loop cached symbolic transpose of strict-upper U into strict-lower U^T
    cached_epoch: u64,
    cached_n: usize,
    inv_q: Vec<u32>,
    ut_p: Vec<u32>,
    ut_col: Vec<u32>,
    ut_val_off: Vec<u32>,
    ut_cursor: Vec<u32>,
    // Wavefront-recycled active-row slot pools (self-cleaning `u32::MAX` maps, zero memset!)
    x_slot: Vec<u32>,
    y_slot: Vec<u32>,
    free_slots: Vec<u32>,
    num_slots: u32,
    pool_words: usize,
    pool_masks: Vec<u64>,
    pool_vals: Vec<f64>,
    // Scratch vectors for current row's active (port, value) pairs
    active_x: Vec<(u16, f64)>,
    active_y: Vec<(u16, f64)>,
    // Compact sparse Y triplets `(perm_row, port_col, val)` retained for single U back-solve
    y_triplets: Vec<(u32, u16, f64)>,
    rhs_tmp: Vec<f64>,
}

impl MaskedSchurWorkspace {
    #[inline]
    fn prepare_wavefront(&mut self, n: usize, words: usize) {
        if self.x_slot.len() < n {
            self.x_slot.resize(n, u32::MAX);
        }
        if self.y_slot.len() < n {
            self.y_slot.resize(n, u32::MAX);
        }
        self.free_slots.clear();
        self.num_slots = 0;
        self.pool_words = words;
        self.y_triplets.clear();
    }

    #[inline]
    fn alloc_slot(&mut self) -> usize {
        if let Some(s) = self.free_slots.pop() {
            let idx = s as usize;
            let mw = idx * self.pool_words;
            self.pool_masks[mw..mw + self.pool_words].fill(0);
            idx
        } else {
            let idx = self.num_slots as usize;
            self.num_slots += 1;
            let words = self.pool_words;
            let needed_m = (idx + 1) * words;
            if self.pool_masks.len() < needed_m {
                self.pool_masks.resize(needed_m.max(64 * words), 0);
            } else {
                self.pool_masks[idx * words..needed_m].fill(0);
            }
            let stride = words * 64;
            let needed_v = (idx + 1) * stride;
            if self.pool_vals.len() < needed_v {
                self.pool_vals.resize(needed_v.max(64 * stride), 0.0);
            }
            idx
        }
    }

    #[inline]
    fn add_seed(&mut self, is_x: bool, row: usize, port: usize, val: f64) {
        let mut s = if is_x {
            self.x_slot[row]
        } else {
            self.y_slot[row]
        };
        if s == u32::MAX {
            let new_s = self.alloc_slot() as u32;
            if is_x {
                self.x_slot[row] = new_s;
            } else {
                self.y_slot[row] = new_s;
            }
            s = new_s;
        }
        let su = s as usize;
        let w = port >> 6;
        let b = port & 63;
        let m_bit = 1u64 << b;
        let m_idx = su * self.pool_words + w;
        let v_idx = su * (self.pool_words * 64) + port;
        let old = self.pool_masks[m_idx];
        if (old & m_bit) == 0 {
            self.pool_masks[m_idx] = old | m_bit;
            self.pool_vals[v_idx] = val;
        } else {
            self.pool_vals[v_idx] += val;
        }
    }
}

impl Default for KLUSolver {
    fn default() -> Self {
        unsafe {
            let common_ptr = Box::into_raw(Box::new(klu_l_common::default()));
            klu_l_defaults(common_ptr);

            KLUSolver {
                common: common_ptr,
                symbolic: std::ptr::null_mut(),
                numeric: std::ptr::null_mut(),
                factor_epoch: 1,
                schur_ws: MaskedSchurWorkspace::default(),
            }
        }
    }
}
impl Drop for KLUSolver {
    fn drop(&mut self) {
        unsafe {
            klu_l_free_symbolic(&mut self.symbolic as *mut *mut klu_l_symbolic, self.common);
            klu_l_free_numeric(&mut self.numeric as *mut *mut klu_l_numeric, self.common);

            if !self.common.is_null() {
                let _ = Box::from_raw(self.common);
            }
        };
    }
}
impl KLUSolver {
    pub unsafe fn solve_sym(&mut self, Ap: *mut i64, Ai: *mut i64, n: i64) -> i64 {
        if !self.symbolic.is_null() {
            klu_l_free_symbolic(&mut self.symbolic as *mut *mut klu_l_symbolic, self.common);
        }
        self.symbolic = klu_l_analyze(n, Ap, Ai, self.common);
        self.factor_epoch = self.factor_epoch.wrapping_add(1);
        (*self.common).status.into()
    }
    pub unsafe fn factor(&mut self, Ap: *mut i64, Ai: *mut i64, Ax: *mut f64) -> i64 {
        if !self.numeric.is_null() {
            klu_l_free_numeric(&mut self.numeric as *mut *mut klu_l_numeric, self.common);
        }
        self.numeric = klu_l_factor(Ap, Ai, Ax, self.symbolic, self.common);
        self.factor_epoch = self.factor_epoch.wrapping_add(1);
        (*self.common).status.into()
    }

    pub unsafe fn refactor(&mut self, Ap: *mut i64, Ai: *mut i64, Ax: *mut f64, _n: i64) -> i64 {
        klu_l_refactor(Ap, Ai, Ax, self.symbolic, self.numeric, self.common);
        (*self.common).status.into()
    }

    pub unsafe fn solve(&mut self, b: *mut f64, n: i64, bn: i64) -> i64 {
        klu_l_solve(self.symbolic, self.numeric, n, bn, b, self.common);
        (*self.common).status.into()
    }

    pub unsafe fn tsolve(&mut self, b: *mut f64, n: i64, bn: i64) -> i64 {
        klu_l_tsolve(self.symbolic, self.numeric, n, bn, b, self.common);
        (*self.common).status.into()
    }

    /// Extract single-block CSC factors `(L, U, P, Q, Rs, scale)` into caller-reused buffers.
    /// Returns `true` if `symbolic` and `numeric` are valid and `nzoff == 0` (single BTF block).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn extract_single_block(
        &mut self,
        lp: &mut Vec<i64>,
        li: &mut Vec<i64>,
        lx: &mut Vec<f64>,
        up: &mut Vec<i64>,
        ui: &mut Vec<i64>,
        ux: &mut Vec<f64>,
        p_perm: &mut Vec<i64>,
        q_perm: &mut Vec<i64>,
        rs: &mut Vec<f64>,
        r_blk: &mut Vec<i64>,
    ) -> Option<i32> {
        if self.symbolic.is_null() || self.numeric.is_null() {
            return None;
        }
        let n = (*self.numeric).n as usize;
        let lnz = (*self.numeric).lnz as usize;
        let unz = (*self.numeric).unz as usize;
        let nzoff = (*self.numeric).nzoff;
        let nblocks = (*self.numeric).nblocks as usize;
        if nzoff != 0 {
            return None;
        }
        lp.resize(n + 1, 0);
        li.resize(lnz, 0);
        lx.resize(lnz, 0.0);
        up.resize(n + 1, 0);
        ui.resize(unz, 0);
        ux.resize(unz, 0.0);
        p_perm.resize(n, 0);
        q_perm.resize(n, 0);
        rs.resize(n, 1.0);
        r_blk.resize(nblocks + 1, 0);

        let mut fp = vec![0i64; n + 1];
        let mut fi = Vec::<i64>::new();
        let mut fx = Vec::<f64>::new();

        let ok = klu_l_extract(
            self.numeric,
            self.symbolic,
            lp.as_mut_ptr(),
            li.as_mut_ptr(),
            lx.as_mut_ptr(),
            up.as_mut_ptr(),
            ui.as_mut_ptr(),
            ux.as_mut_ptr(),
            fp.as_mut_ptr(),
            fi.as_mut_ptr(),
            fx.as_mut_ptr(),
            p_perm.as_mut_ptr(),
            q_perm.as_mut_ptr(),
            rs.as_mut_ptr(),
            r_blk.as_mut_ptr(),
            self.common,
        );
        if ok == 1 {
            Some((*self.common).scale)
        } else {
            None
        }
    }

    /// Cold-loop builder: caches `inv_q` and the symbolic index map `(ut_p, ut_col, ut_val_off)`
    /// pointing directly into `Numeric->LUbx[0]`. Rebuilt ONLY when `factor()` runs (never on `refactor()`).
    unsafe fn ensure_cold_ut_cache(&mut self, n: usize) -> bool {
        let ws = &mut self.schur_ws;
        if ws.cached_epoch == self.factor_epoch && ws.cached_n == n {
            return true;
        }
        let q_ptr = (*self.symbolic).Q;
        let uip_ptr = (*self.numeric).Uip;
        let ulen_ptr = (*self.numeric).Ulen;
        let lubx_ptr = *(*self.numeric).LUbx;
        if q_ptr.is_null() || uip_ptr.is_null() || ulen_ptr.is_null() || lubx_ptr.is_null() {
            return false;
        }
        let lubx_i64 = lubx_ptr as *const i64;

        ws.inv_q.resize(n, 0);
        for r in 0..n {
            ws.inv_q[*q_ptr.add(r) as usize] = r as u32;
        }

        ws.ut_p.clear();
        ws.ut_p.resize(n + 1, 0);
        for col in 0..n {
            let uip = *uip_ptr.add(col) as usize;
            let ulen = *ulen_ptr.add(col) as usize;
            for t in 0..ulen {
                let row = *lubx_i64.add(uip + t) as usize;
                ws.ut_p[row + 1] += 1;
            }
        }
        for r in 0..n {
            ws.ut_p[r + 1] += ws.ut_p[r];
        }
        let ut_nnz = ws.ut_p[n] as usize;
        ws.ut_col.resize(ut_nnz, 0);
        ws.ut_val_off.resize(ut_nnz, 0);
        ws.ut_cursor.resize(n, 0);
        ws.ut_cursor.copy_from_slice(&ws.ut_p[..n]);

        for col in 0..n {
            let uip = *uip_ptr.add(col) as usize;
            let ulen = *ulen_ptr.add(col) as usize;
            let val_base = uip + ulen;
            for t in 0..ulen {
                let row = *lubx_i64.add(uip + t) as usize;
                let dst = ws.ut_cursor[row] as usize;
                ws.ut_col[dst] = col as u32;
                ws.ut_val_off[dst] = (val_base + t) as u32;
                ws.ut_cursor[row] = (dst + 1) as u32;
            }
        }

        ws.cached_epoch = self.factor_epoch;
        ws.cached_n = n;
        true
    }

    /// Zero-Copy Wavefront-Pooled Masked Fused Dual-Sparse Schur evaluation:
    /// Computes `s_col_major[j * k + i] -= (W^T J0^{-1} U)_{i, j}` in-place for all `k` ports
    /// in ONE single lockstep pass `r = 0..n`, reading `L` and `U` directly via raw pointers
    /// from KLU's `Numeric->LUbx[0]` without calling `klu_l_extract` or materializing `X`.
    pub unsafe fn factor_schur_fused(
        &mut self,
        n: usize,
        u_cols: &[Vec<(usize, f64)>],
        w_rows: &[Vec<(usize, f64)>],
        s_col_major: &mut [f64], // column-major k x k (`DMatrix::as_mut_slice`): s[j * k + i]
    ) -> bool {
        let k = u_cols.len();
        debug_assert_eq!(w_rows.len(), k);
        debug_assert_eq!(s_col_major.len(), k * k);
        if k == 0 {
            return true;
        }
        if self.symbolic.is_null() || self.numeric.is_null() {
            return false;
        }
        let num = &*self.numeric;
        if (num.n as usize) != n || num.nblocks != 1 || num.nzoff != 0 || num.LUbx.is_null() {
            return false;
        }
        if !self.ensure_cold_ut_cache(n) {
            return false;
        }

        let pinv_ptr = (*self.numeric).Pinv;
        let rs_ptr = (*self.numeric).Rs;
        let u_diag_ptr = (*self.numeric).Udiag as *const f64;
        let lip_ptr = (*self.numeric).Lip;
        let llen_ptr = (*self.numeric).Llen;
        let lubx_ptr = *(*self.numeric).LUbx;
        let lubx_i64 = lubx_ptr as *const i64;
        let lubx_f64 = lubx_ptr as *const f64;
        let do_scale = (*self.common).scale > 0 && !rs_ptr.is_null();

        let words = k.div_ceil(64);
        let stride = words * 64;
        let mut word_lanes = [(0usize, 0usize, 0.0f64); 64];
        let ws = &mut self.schur_ws;
        ws.prepare_wavefront(n, words);

        // Seed sparse RHS of U^T * X = Q^T * W_b and L * Y = D_R^{-1} * P * U_b
        for (port, w_row) in w_rows.iter().enumerate() {
            for &(orig_col, val) in w_row {
                if val != 0.0 {
                    let r = ws.inv_q[orig_col] as usize;
                    ws.add_seed(true, r, port, val);
                }
            }
        }
        for (port, u_col) in u_cols.iter().enumerate() {
            for &(orig_row, val) in u_col {
                if val != 0.0 {
                    let r = *pinv_ptr.add(orig_row) as usize;
                    let scaled = if do_scale { val / *rs_ptr.add(r) } else { val };
                    ws.add_seed(false, r, port, scaled);
                }
            }
        }

        // Single lockstep forward pass `r = 0..n` over both U^T and L!
        for r in 0..n {
            let sx = ws.x_slot[r];
            let sy = ws.y_slot[r];
            if (sx & sy) == u32::MAX {
                continue;
            }

            // 1. Finalize row `r` of X (if active), scatter down column `r` of U^T, and recycle `sx`!
            ws.active_x.clear();
            if sx != u32::MAX {
                ws.x_slot[r] = u32::MAX;
                let su = sx as usize;
                let inv_diag = 1.0 / *u_diag_ptr.add(r);
                let ut_start = ws.ut_p[r] as usize;
                let ut_end = ws.ut_p[r + 1] as usize;
                let has_children = ut_end > ut_start;

                for w in 0..words {
                    let mut mm = ws.pool_masks[su * words + w];
                    if mm == 0 {
                        continue;
                    }
                    let base_port = w * 64;
                    let slot_v_base = su * stride + base_port;
                    let mut w_cnt = 0usize;
                    let mut nz_mask = 0u64;
                    while mm != 0 {
                        let b = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        let xr = ws.pool_vals[slot_v_base + b] * inv_diag;
                        if xr != 0.0 {
                            let port = base_port + b;
                            ws.active_x.push((port as u16, xr));
                            if has_children {
                                word_lanes[w_cnt] = (b, base_port + b, xr);
                                w_cnt += 1;
                                nz_mask |= 1u64 << b;
                            }
                        }
                    }
                    if w_cnt == 1 {
                        let (_, port_off, xr) = word_lanes[0];
                        for idx in ut_start..ut_end {
                            let child = ws.ut_col[idx] as usize;
                            let ut_val = *lubx_f64.add(ws.ut_val_off[idx] as usize);
                            let prod = ut_val * xr;
                            let mut cs = ws.x_slot[child];
                            if cs == u32::MAX {
                                cs = ws.alloc_slot() as u32;
                                ws.x_slot[child] = cs;
                            }
                            let csu = cs as usize;
                            let m_idx = csu * words + w;
                            let old = ws.pool_masks[m_idx];
                            if (old & nz_mask) == 0 {
                                ws.pool_masks[m_idx] = old | nz_mask;
                                ws.pool_vals[csu * stride + port_off] = -prod;
                            } else {
                                ws.pool_vals[csu * stride + port_off] -= prod;
                            }
                        }
                    } else if w_cnt > 1 {
                        for idx in ut_start..ut_end {
                            let child = ws.ut_col[idx] as usize;
                            let ut_val = *lubx_f64.add(ws.ut_val_off[idx] as usize);
                            let mut cs = ws.x_slot[child];
                            if cs == u32::MAX {
                                cs = ws.alloc_slot() as u32;
                                ws.x_slot[child] = cs;
                            }
                            let csu = cs as usize;
                            let m_idx = csu * words + w;
                            let old = ws.pool_masks[m_idx];
                            let newly_on = nz_mask & !old;
                            ws.pool_masks[m_idx] = old | nz_mask;
                            let dst_vals = &mut ws.pool_vals[csu * stride..(csu + 1) * stride];
                            if old == 0 {
                                for &(_, port_off, xr) in &word_lanes[..w_cnt] {
                                    dst_vals[port_off] = -ut_val * xr;
                                }
                            } else if newly_on == 0 {
                                for &(_, port_off, xr) in &word_lanes[..w_cnt] {
                                    dst_vals[port_off] -= ut_val * xr;
                                }
                            } else {
                                for &(b, port_off, xr) in &word_lanes[..w_cnt] {
                                    let prod = ut_val * xr;
                                    if (newly_on & (1u64 << b)) != 0 {
                                        dst_vals[port_off] = -prod;
                                    } else {
                                        dst_vals[port_off] -= prod;
                                    }
                                }
                            }
                        }
                    }
                }
                ws.free_slots.push(sx);
            }

            // 2. Finalize row `r` of Y (if active), fuse S -= X_r^T * Y_r, scatter down L, and recycle `sy`!
            if sy != u32::MAX {
                ws.y_slot[r] = u32::MAX;
                let su = sy as usize;
                let lip = *lip_ptr.add(r) as usize;
                let llen = *llen_ptr.add(r) as usize;
                let li_col = std::slice::from_raw_parts(lubx_i64.add(lip), llen);
                let lx_col = std::slice::from_raw_parts(lubx_f64.add(lip + llen), llen);
                let has_children = llen > 0;
                ws.active_y.clear();

                for w in 0..words {
                    let mut mm = ws.pool_masks[su * words + w];
                    if mm == 0 {
                        continue;
                    }
                    let base_port = w * 64;
                    let slot_v_base = su * stride + base_port;
                    let mut w_cnt = 0usize;
                    let mut nz_mask = 0u64;
                    while mm != 0 {
                        let b = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        let yr = ws.pool_vals[slot_v_base + b];
                        if yr != 0.0 {
                            let port = base_port + b;
                            ws.active_y.push((port as u16, yr));
                            ws.y_triplets.push((r as u32, port as u16, yr));
                            if has_children {
                                word_lanes[w_cnt] = (b, port, yr);
                                w_cnt += 1;
                                nz_mask |= 1u64 << b;
                            }
                        }
                    }
                    if w_cnt == 1 {
                        let (_, port_off, yr) = word_lanes[0];
                        for t in 0..llen {
                            let child = li_col[t] as usize;
                            let prod = lx_col[t] * yr;
                            let mut cs = ws.y_slot[child];
                            if cs == u32::MAX {
                                cs = ws.alloc_slot() as u32;
                                ws.y_slot[child] = cs;
                            }
                            let csu = cs as usize;
                            let m_idx = csu * words + w;
                            let old = ws.pool_masks[m_idx];
                            if (old & nz_mask) == 0 {
                                ws.pool_masks[m_idx] = old | nz_mask;
                                ws.pool_vals[csu * stride + port_off] = -prod;
                            } else {
                                ws.pool_vals[csu * stride + port_off] -= prod;
                            }
                        }
                    } else if w_cnt > 1 {
                        for t in 0..llen {
                            let child = li_col[t] as usize;
                            let l_val = lx_col[t];
                            let mut cs = ws.y_slot[child];
                            if cs == u32::MAX {
                                cs = ws.alloc_slot() as u32;
                                ws.y_slot[child] = cs;
                            }
                            let csu = cs as usize;
                            let m_idx = csu * words + w;
                            let old = ws.pool_masks[m_idx];
                            let newly_on = nz_mask & !old;
                            ws.pool_masks[m_idx] = old | nz_mask;
                            let dst_vals = &mut ws.pool_vals[csu * stride..(csu + 1) * stride];
                            if old == 0 {
                                for &(_, port_off, yr) in &word_lanes[..w_cnt] {
                                    dst_vals[port_off] = -l_val * yr;
                                }
                            } else if newly_on == 0 {
                                for &(_, port_off, yr) in &word_lanes[..w_cnt] {
                                    dst_vals[port_off] -= l_val * yr;
                                }
                            } else {
                                for &(b, port_off, yr) in &word_lanes[..w_cnt] {
                                    let prod = l_val * yr;
                                    if (newly_on & (1u64 << b)) != 0 {
                                        dst_vals[port_off] = -prod;
                                    } else {
                                        dst_vals[port_off] -= prod;
                                    }
                                }
                            }
                        }
                    }
                }
                ws.free_slots.push(sy);

                // Fused column-major outer product: S[:, jy] -= X_{r,:} * Y_{r, jy}
                if !ws.active_x.is_empty() && !ws.active_y.is_empty() {
                    for &(jy, yv) in &ws.active_y {
                        let s_col = &mut s_col_major[(jy as usize) * k..(jy as usize + 1) * k];
                        for &(ix, xv) in &ws.active_x {
                            s_col[ix as usize] -= xv * yv;
                        }
                    }
                }
            }
        }
        true
    }

    /// Zero-copy bulk recovery `delta0 -= Q * U^{-1} * (Y * delta_u)` reading `U` directly from `LUbx[0]`.
    pub unsafe fn backsolve_schur_fused(&mut self, n: usize, delta_u: &[f64], delta0: &mut [f64]) {
        let ws = &mut self.schur_ws;
        ws.rhs_tmp.clear();
        ws.rhs_tmp.resize(n, 0.0);
        for &(r, col_j, yr) in &ws.y_triplets {
            ws.rhs_tmp[r as usize] += yr * delta_u[col_j as usize];
        }

        let uip_ptr = (*self.numeric).Uip;
        let ulen_ptr = (*self.numeric).Ulen;
        let u_diag_ptr = (*self.numeric).Udiag as *const f64;
        let lubx_ptr = *(*self.numeric).LUbx;
        let lubx_i64 = lubx_ptr as *const i64;
        let lubx_f64 = lubx_ptr as *const f64;
        let q_ptr = (*self.symbolic).Q;

        for col in (0..n).rev() {
            let zk_raw = ws.rhs_tmp[col];
            if zk_raw == 0.0 {
                continue;
            }
            let zk = zk_raw / *u_diag_ptr.add(col);
            ws.rhs_tmp[col] = zk;
            let uip = *uip_ptr.add(col) as usize;
            let ulen = *ulen_ptr.add(col) as usize;
            let ui_col = std::slice::from_raw_parts(lubx_i64.add(uip), ulen);
            let ux_col = std::slice::from_raw_parts(lubx_f64.add(uip + ulen), ulen);
            for t in 0..ulen {
                ws.rhs_tmp[ui_col[t] as usize] -= ux_col[t] * zk;
            }
        }
        for col in 0..n {
            let zk = ws.rhs_tmp[col];
            if zk != 0.0 {
                delta0[*q_ptr.add(col) as usize] -= zk;
            }
        }
    }

    pub fn reset(&mut self) {
        unsafe {
            klu_l_free_symbolic(&mut self.symbolic as *mut *mut klu_l_symbolic, self.common);

            klu_l_free_numeric(&mut self.numeric as *mut *mut klu_l_numeric, self.common);

            *self.common = klu_l_common::default();
            self.symbolic = std::ptr::null_mut();
            self.numeric = std::ptr::null_mut();
            self.factor_epoch = self.factor_epoch.wrapping_add(1);

            klu_l_defaults(self.common);
        }
    }
}
#[test]
fn drop_test() {
    let klu = KLUSolver::default();
    drop(klu);
}
#[test]
fn reset_test() {
    let mut klu = KLUSolver::default();
    klu.reset();
}

#[test]
fn extract_matches_klu_solve_exact() {
    // Nonsymmetric 4x4 irreducibly connected test matrix in CSC
    let mut ap: Vec<i64> = vec![0, 3, 6, 9, 12];
    let mut ai: Vec<i64> = vec![
        0, 1, 3, // col 0
        0, 1, 2, // col 1
        1, 2, 3, // col 2
        0, 2, 3, // col 3
    ];
    let mut ax: Vec<f64> = vec![
        10.0, -2.5, 0.7, // col 0
        -1.3, 8.2, -3.1, // col 1
        0.9, 6.4, -1.8, // col 2
        -0.4, 2.2, 9.5, // col 3
    ];
    let b_orig = vec![1.5, -2.0, 3.25, -0.75];
    let mut b_ref = b_orig.clone();

    let mut klu = KLUSolver::default();
    unsafe {
        assert_eq!(klu.solve_sym(ap.as_mut_ptr(), ai.as_mut_ptr(), 4), 0);
        assert_eq!(
            klu.factor(ap.as_mut_ptr(), ai.as_mut_ptr(), ax.as_mut_ptr()),
            0
        );
        assert_eq!(klu.solve(b_ref.as_mut_ptr(), 4, 1), 0);

        let (mut lp, mut li, mut lx) = (Vec::new(), Vec::new(), Vec::new());
        let (mut up, mut ui, mut ux) = (Vec::new(), Vec::new(), Vec::new());
        let (mut p, mut q, mut rs, mut r_blk) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let scale = klu
            .extract_single_block(
                &mut lp, &mut li, &mut lx, &mut up, &mut ui, &mut ux, &mut p, &mut q, &mut rs,
                &mut r_blk,
            )
            .expect("extract succeeded");
        println!("scale={scale}, P={p:?}, Q={q:?}, Rs={rs:?}");
        println!("Lp={lp:?}, Li={li:?}, Lx={lx:?}");
        println!("Up={up:?}, Ui={ui:?}, Ux={ux:?}");

        // SuiteSparse KLU convention (klu_extract.c):
        //   L * U = R \ A(P, Q)   OR   (R \ A)(P, Q)? Let's test both and assert < 1e-14!
        let solve_with = |div_orig: bool| -> Vec<f64> {
            let mut y = vec![0.0; 4];
            for k in 0..4 {
                let pk = p[k] as usize;
                y[k] = if scale > 0 {
                    if div_orig {
                        b_orig[pk] / rs[pk]
                    } else {
                        b_orig[pk] / rs[k]
                    }
                } else {
                    b_orig[pk]
                };
            }
            // Forward solve L * y = rhs (CSC L with unit or explicit diagonal)
            for k in 0..4 {
                let mut diag = 1.0;
                let start = lp[k] as usize;
                let end = lp[k + 1] as usize;
                for idx in start..end {
                    if li[idx] as usize == k {
                        diag = lx[idx];
                    }
                }
                y[k] /= diag;
                let yk = y[k];
                for idx in start..end {
                    let row = li[idx] as usize;
                    if row > k {
                        y[row] -= lx[idx] * yk;
                    }
                }
            }
            // Backward solve U * z = y (CSC U)
            let mut z = y;
            for k in (0..4).rev() {
                let start = up[k] as usize;
                let end = up[k + 1] as usize;
                let mut diag = 1.0;
                for idx in start..end {
                    if ui[idx] as usize == k {
                        diag = ux[idx];
                    }
                }
                z[k] /= diag;
                let zk = z[k];
                for idx in start..end {
                    let row = ui[idx] as usize;
                    if row < k {
                        z[row] -= ux[idx] * zk;
                    }
                }
            }
            let mut x = vec![0.0; 4];
            for k in 0..4 {
                x[q[k] as usize] = z[k];
            }
            x
        };

        let x_orig = solve_with(true);
        let x_perm = solve_with(false);
        let err_orig: f64 = x_orig
            .iter()
            .zip(&b_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let err_perm: f64 = x_perm
            .iter()
            .zip(&b_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        println!("err_orig={err_orig:.3e}, err_perm={err_perm:.3e}");
        assert!(err_orig.min(err_perm) < 1e-14);

        // Also test multi-strip Masked Fused Schur (k = 70 > 64!) against exact dense reference!
        let k = 70usize;
        let mut u_cols = Vec::with_capacity(k);
        let mut w_rows = Vec::with_capacity(k);
        for j in 0..k {
            u_cols.push(vec![(j % 4, 1.0 + 0.1 * (j as f64)), ((j + 1) % 4, -0.35)]);
            w_rows.push(vec![((j + 2) % 4, 0.8 - 0.02 * (j as f64))]);
        }
        let mut s_fused = vec![2.5f64; k * k];
        let mut s_ref = s_fused.clone();

        // Dense reference via klu_l_solve
        let mut z_dense = vec![0.0f64; 4 * k];
        for j in 0..k {
            for &(r, v) in &u_cols[j] {
                z_dense[j * 4 + r] += v;
            }
        }
        assert_eq!(klu.solve(z_dense.as_mut_ptr(), 4, k as i64), 0);
        for i in 0..k {
            for j in 0..k {
                let mut dot = 0.0;
                for &(c, wv) in &w_rows[i] {
                    dot += wv * z_dense[j * 4 + c];
                }
                s_ref[j * k + i] -= dot;
            }
        }

        assert!(klu.factor_schur_fused(4, &u_cols, &w_rows, &mut s_fused));
        let max_ds: f64 = s_fused
            .iter()
            .zip(&s_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        println!("70-port multi-strip (cold) max|S_fused - S_ref| = {max_ds:.3e}");
        assert!(max_ds < 1e-13);

        let du: Vec<f64> = (0..k).map(|j| 0.05 * ((j as f64) - 30.0)).collect();
        let mut d0_fused = b_ref.clone();
        let mut d0_ref = b_ref.clone();
        for j in 0..k {
            for r in 0..4 {
                d0_ref[r] -= du[j] * z_dense[j * 4 + r];
            }
        }
        klu.backsolve_schur_fused(4, &du, &mut d0_fused);
        let max_dd0: f64 = d0_fused
            .iter()
            .zip(&d0_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        println!("70-port backsolve (cold) max|d0_fused - d0_ref| = {max_dd0:.3e}");
        assert!(max_dd0 < 1e-13);

        // Now modify numerical values via `refactor` (WITHOUT rebuilding cold UT symbolic cache!)
        let mut ax2: Vec<f64> = vec![
            12.4, -1.9, 1.1, // col 0
            -0.8, 9.7, -2.6, // col 1
            1.4, 7.1, -2.3, // col 2
            -0.9, 1.7, 11.2, // col 3
        ];
        assert_eq!(
            klu.refactor(ap.as_mut_ptr(), ai.as_mut_ptr(), ax2.as_mut_ptr(), 4),
            0
        );
        let mut s_fused2 = vec![1.75f64; k * k];
        let mut s_ref2 = s_fused2.clone();
        let mut z_dense2 = vec![0.0f64; 4 * k];
        for j in 0..k {
            for &(r, v) in &u_cols[j] {
                z_dense2[j * 4 + r] += v;
            }
        }
        assert_eq!(klu.solve(z_dense2.as_mut_ptr(), 4, k as i64), 0);
        for i in 0..k {
            for j in 0..k {
                let mut dot = 0.0;
                for &(c, wv) in &w_rows[i] {
                    dot += wv * z_dense2[j * 4 + c];
                }
                s_ref2[j * k + i] -= dot;
            }
        }
        assert!(klu.factor_schur_fused(4, &u_cols, &w_rows, &mut s_fused2));
        let max_ds2: f64 = s_fused2
            .iter()
            .zip(&s_ref2)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        println!(
            "70-port multi-strip (warm refactor, zero-copy) max|S_fused - S_ref| = {max_ds2:.3e}"
        );
        assert!(max_ds2 < 1e-13);
    }
}
unsafe impl Send for KLUSolver {}
unsafe impl Sync for KLUSolver {}
