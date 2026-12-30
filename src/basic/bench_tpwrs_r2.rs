//! TPWRS R2 targeted benchmark & numerical verification suite.
//!
//! Covers Reviewer 1's remaining comments on a single consistent RustPower build
//! with zero Bevy ECS overhead in all solver kernels:
//!   1. Comment 1 (Fairer V1 baseline): compares V0, V1 (3-step), V1-map-perm
//!      (fused active-only kernel + S reuse + preallocated CSC + cached dest map
//!      on permuted Ybus), V1-map-nat (same on natural unpermuted Ybus), and V2
//!      (prefix direct addressing) across BOTH cold first-Jacobian and warm
//!      iteration-loop timings.
//!   2. Comment 3 (Dynamic sequences): pure solver-level N-1 pattern-preserving
//!      line outages, structural topology edits (CSR->CSC rebuild), and pure
//!      solver-level PV-to-PQ bus-type switching (zero ECS overhead).
//!   3. Comment 5 (Stressed cases near Q-limits / voltage collapse): compares
//!      unpermuted vs [PQ|PV|slack]-permuted Jacobian entries, Newton-step
//!      relative backward error, KLU fill-in (lnz+unz, nzoff, nblocks), and
//!      convergence outcomes.
//!
//! Run on the remote benchmark machine with:
//!   cargo test --release --features klu bench_tpwrs_r2 -- --ignored --nocapture
//! (or `--features klu_dyn` if using dynamic KLU).

use std::hint::black_box;
use std::time::Instant;

use nalgebra::DVector;
use nalgebra_sparse::{CooMatrix, CscMatrix, CsrMatrix};
use num_complex::Complex64;

use crate::basic::dsbus_dv::{dSbus_dV, dSbus_dV_old};
use crate::basic::ecs::elements::PPNetwork;
use crate::basic::ecs::network::{DataOps, PowerFlow, PowerGrid};
use crate::basic::ecs::powerflow::systems::PowerFlowMat;
use crate::basic::jacobian_cache::JacobianCache as V4JacobianCache;
use crate::basic::new_dsdvbus4::fill_jacobian_v4;
use crate::basic::newtonpf::{
    JacobianCache as V1Cache, build_jacobian, build_jacobian_cached, csc_matvec_and_scalc,
    newton_pf, newton_pf_old, newton_pf_v0,
};
use crate::basic::solver::{KLUSolver, Solve};
use crate::basic::sparse::utils::permute_csr_to_csc_sort_free;
use crate::io::pandapower::Network;

// ─── Helper: load benchmark cases ────────────────────────────────────────────

fn extract_mat(net: Network) -> PowerFlowMat {
    let mut pf = PowerGrid::default();
    pf.world_mut().insert_resource(PPNetwork(net));
    pf.init_pf_net();
    pf.world()
        .get_resource::<PowerFlowMat>()
        .expect("init_pf_net did not produce PowerFlowMat")
        .clone()
}

fn load_cases() -> Vec<(&'static str, PowerFlowMat, usize)> {
    let mut cases = Vec::new();
    let net39: Network = serde_json::from_str(crate::testcases::case_ieee39::IEEE_39).unwrap();
    cases.push(("IEEE 39", extract_mat(net39), 300usize));

    if let Ok(dir) = std::env::var("CARGO_MANIFEST_DIR") {
        for (name, rel, repeats) in [
            ("IEEE 118", "cases/IEEE118/data.zip", 300usize),
            ("PEGASE 9241", "cases/pegase9241/data.zip", 30usize),
        ] {
            let path = format!("{dir}/{rel}");
            if let Ok(net) = crate::io::pandapower::load_csv_zip(&path) {
                cases.push((name, extract_mat(net), repeats));
            } else {
                println!("[WARN] Case {name} not found at {path}; skipping.");
            }
        }
    }
    cases
}

/// Recover natural-order CSR and CSC Ybus plus natural-order Sbus/Vinit/bus-type maps
/// from a `[PQ | PV | slack]`-permuted `PowerFlowMat`.
struct NaturalSystem {
    y_csr: CsrMatrix<Complex64>,
    y_csc: CscMatrix<Complex64>,
    s_bus: DVector<Complex64>,
    v_init: DVector<Complex64>,
    /// Natural bus indices classified as PQ (sorted ascending)
    pq_buses: Vec<usize>,
    /// Natural bus indices classified as PV (sorted ascending)
    pv_buses: Vec<usize>,
    /// Natural bus indices classified as slack (sorted ascending)
    slack_buses: Vec<usize>,
    /// Natural -> active angle column index (Some(0..a) for PQ/PV, None for slack)
    theta_pos: Vec<Option<usize>>,
    /// Natural -> PQ magnitude offset (Some(0..q) for PQ, None for PV/slack)
    vm_pos: Vec<Option<usize>>,
    /// Active buses in ascending natural order (len = a)
    active_buses: Vec<usize>,
}

fn build_natural_system(mat: &PowerFlowMat) -> NaturalSystem {
    let n = mat.y_bus.ncols();
    let npq = mat.npq;
    let npv = mat.npv;
    let n_active = npq + npv;

    let mut coo = CooMatrix::new(n, n);
    for (r_p, c_p, &val) in mat.y_bus.triplet_iter() {
        coo.push(mat.from_perm[r_p], mat.from_perm[c_p], val);
    }
    let y_csr = CsrMatrix::from(&coo);
    let y_csc = CscMatrix::from(&coo);

    let mut s_bus = DVector::zeros(n);
    let mut v_init = DVector::zeros(n);
    for p in 0..n {
        let orig = mat.from_perm[p];
        s_bus[orig] = mat.s_bus[p];
        v_init[orig] = mat.v_bus_init[p];
    }

    let mut pq_buses: Vec<usize> = (0..npq).map(|p| mat.from_perm[p]).collect();
    let mut pv_buses: Vec<usize> = (npq..n_active).map(|p| mat.from_perm[p]).collect();
    let mut slack_buses: Vec<usize> = (n_active..n).map(|p| mat.from_perm[p]).collect();
    pq_buses.sort_unstable();
    pv_buses.sort_unstable();
    slack_buses.sort_unstable();

    let mut active_buses = Vec::with_capacity(n_active);
    active_buses.extend_from_slice(&pq_buses);
    active_buses.extend_from_slice(&pv_buses);
    active_buses.sort_unstable();

    let mut theta_pos = vec![None; n];
    for (idx, &b) in active_buses.iter().enumerate() {
        theta_pos[b] = Some(idx);
    }
    let mut vm_pos = vec![None; n];
    for (idx, &b) in pq_buses.iter().enumerate() {
        vm_pos[b] = Some(idx);
    }

    NaturalSystem {
        y_csr,
        y_csc,
        s_bus,
        v_init,
        pq_buses,
        pv_buses,
        slack_buses,
        theta_pos,
        vm_pos,
        active_buses,
    }
}

// ─── Reviewer 1's Fairer V1 Baseline: Fused Active-Only + S Reuse + Cached Map ─

/// Precomputed per-entry destination map for Reviewer 1's stronger V1 baseline:
/// uses the EXACT same fused active-only derivative kernel, nodal-power S reuse,
/// and preallocated CSC output buffer as V2, replacing prefix addressing with
/// precomputed cached destination offsets.
#[derive(Clone)]
struct CachedMapJacobian {
    j_col_ptrs: Vec<usize>,
    j_row_indices: Vec<usize>,
    nnz_j: usize,
    // PQ bus columns (length = n_pq):
    pq_bus_id: Vec<usize>,
    pq_both_range: Vec<(usize, usize)>,
    pq_ponly_range: Vec<(usize, usize)>,
    pq_both_y: Vec<u32>,
    pq_both_j11: Vec<u32>,
    pq_both_j21: Vec<u32>,
    pq_both_j12: Vec<u32>,
    pq_both_j22: Vec<u32>,
    pq_ponly_y: Vec<u32>,
    pq_ponly_j11: Vec<u32>,
    pq_ponly_j12: Vec<u32>,
    pq_diag_j11: Vec<u32>,
    pq_diag_j21: Vec<u32>,
    pq_diag_j12: Vec<u32>,
    pq_diag_j22: Vec<u32>,
    // PV bus columns (length = n_pv):
    pv_bus_id: Vec<usize>,
    pv_both_range: Vec<(usize, usize)>,
    pv_ponly_range: Vec<(usize, usize)>,
    pv_both_y: Vec<u32>,
    pv_both_j11: Vec<u32>,
    pv_both_j21: Vec<u32>,
    pv_ponly_y: Vec<u32>,
    pv_ponly_j11: Vec<u32>,
    pv_diag_j11: Vec<u32>,
}

impl CachedMapJacobian {
    /// Build CSC structure and per-entry destination maps for ANY bus ordering
    /// specified by `(active_buses, pq_buses, theta_pos, vm_pos)`.
    fn build(
        y_col_offsets: &[usize],
        y_row_indices: &[usize],
        active_buses: &[usize],
        pq_buses: &[usize],
        theta_pos: &[Option<usize>],
        vm_pos: &[Option<usize>],
    ) -> Self {
        let a = active_buses.len();
        let q = pq_buses.len();
        let n_cols = a + q;

        // Pass 1: build sorted CSC j_col_ptrs and j_row_indices, recording for each
        // active bus column the exact destination offset of every retained Ybus entry.
        let mut j_col_ptrs = Vec::with_capacity(n_cols + 1);
        let mut j_row_indices = Vec::new();

        // Temporary per-Ybus-entry destination slots for P-row and Q-row in theta col.
        let y_nnz = y_row_indices.len();
        let mut y_to_theta_p = vec![u32::MAX; y_nnz];
        let mut y_to_theta_q = vec![u32::MAX; y_nnz];
        let mut y_to_vm_p = vec![u32::MAX; y_nnz];
        let mut y_to_vm_q = vec![u32::MAX; y_nnz];

        // Angle columns: l = 0..a (bus = active_buses[l])
        let mut tmp_p: Vec<(usize, usize)> = Vec::new();
        let mut tmp_q: Vec<(usize, usize)> = Vec::new();
        for &k in active_buses {
            j_col_ptrs.push(j_row_indices.len());
            let start = y_col_offsets[k];
            let end = y_col_offsets[k + 1];
            tmp_p.clear();
            tmp_q.clear();
            for y_ptr in start..end {
                let i = y_row_indices[y_ptr];
                if let Some(rp) = theta_pos[i] {
                    tmp_p.push((rp, y_ptr));
                }
                if let Some(rq) = vm_pos[i] {
                    tmp_q.push((a + rq, y_ptr));
                }
            }
            // Note: if Ybus rows are sorted and theta_pos/vm_pos are monotone on sorted
            // bus subsets (true for both natural ascending order and [PQ|PV|slack] order),
            // tmp_p and tmp_q are already sorted; sort defensively only if needed.
            for &(row, y_ptr) in &tmp_p {
                let dst = j_row_indices.len() as u32;
                j_row_indices.push(row);
                y_to_theta_p[y_ptr] = dst;
            }
            for &(row, y_ptr) in &tmp_q {
                let dst = j_row_indices.len() as u32;
                j_row_indices.push(row);
                y_to_theta_q[y_ptr] = dst;
            }
        }

        // Magnitude columns: l = a..a+q (bus = pq_buses[m])
        for &k in pq_buses {
            j_col_ptrs.push(j_row_indices.len());
            let start = y_col_offsets[k];
            let end = y_col_offsets[k + 1];
            tmp_p.clear();
            tmp_q.clear();
            for y_ptr in start..end {
                let i = y_row_indices[y_ptr];
                if let Some(rp) = theta_pos[i] {
                    tmp_p.push((rp, y_ptr));
                }
                if let Some(rq) = vm_pos[i] {
                    tmp_q.push((a + rq, y_ptr));
                }
            }
            for &(row, y_ptr) in &tmp_p {
                let dst = j_row_indices.len() as u32;
                j_row_indices.push(row);
                y_to_vm_p[y_ptr] = dst;
            }
            for &(row, y_ptr) in &tmp_q {
                let dst = j_row_indices.len() as u32;
                j_row_indices.push(row);
                y_to_vm_q[y_ptr] = dst;
            }
        }
        j_col_ptrs.push(j_row_indices.len());
        let nnz_j = j_row_indices.len();

        // Pass 2: pack branch-free per-entry cached destination tables for PQ and PV columns.
        let mut pq_bus_id = Vec::with_capacity(q);
        let mut pq_both_range = Vec::with_capacity(q);
        let mut pq_ponly_range = Vec::with_capacity(q);
        let mut pq_both_y = Vec::new();
        let mut pq_both_j11 = Vec::new();
        let mut pq_both_j21 = Vec::new();
        let mut pq_both_j12 = Vec::new();
        let mut pq_both_j22 = Vec::new();
        let mut pq_ponly_y = Vec::new();
        let mut pq_ponly_j11 = Vec::new();
        let mut pq_ponly_j12 = Vec::new();
        let mut pq_diag_j11 = Vec::with_capacity(q);
        let mut pq_diag_j21 = Vec::with_capacity(q);
        let mut pq_diag_j12 = Vec::with_capacity(q);
        let mut pq_diag_j22 = Vec::with_capacity(q);

        let n_pv = a - q;
        let mut pv_bus_id = Vec::with_capacity(n_pv);
        let mut pv_both_range = Vec::with_capacity(n_pv);
        let mut pv_ponly_range = Vec::with_capacity(n_pv);
        let mut pv_both_y = Vec::new();
        let mut pv_both_j11 = Vec::new();
        let mut pv_both_j21 = Vec::new();
        let mut pv_ponly_y = Vec::new();
        let mut pv_ponly_j11 = Vec::new();
        let mut pv_diag_j11 = Vec::with_capacity(n_pv);

        for &k in active_buses {
            let start = y_col_offsets[k];
            let end = y_col_offsets[k + 1];
            if vm_pos[k].is_some() {
                pq_bus_id.push(k);
                let b0 = pq_both_y.len();
                let p0 = pq_ponly_y.len();
                let mut d11 = u32::MAX;
                let mut d21 = u32::MAX;
                let mut d12 = u32::MAX;
                let mut d22 = u32::MAX;
                for y_ptr in start..end {
                    let i = y_row_indices[y_ptr];
                    if theta_pos[i].is_none() {
                        continue;
                    }
                    let j11 = y_to_theta_p[y_ptr];
                    let j12 = y_to_vm_p[y_ptr];
                    if vm_pos[i].is_some() {
                        let j21 = y_to_theta_q[y_ptr];
                        let j22 = y_to_vm_q[y_ptr];
                        pq_both_y.push(y_ptr as u32);
                        pq_both_j11.push(j11);
                        pq_both_j21.push(j21);
                        pq_both_j12.push(j12);
                        pq_both_j22.push(j22);
                        if i == k {
                            d11 = j11;
                            d21 = j21;
                            d12 = j12;
                            d22 = j22;
                        }
                    } else {
                        pq_ponly_y.push(y_ptr as u32);
                        pq_ponly_j11.push(j11);
                        pq_ponly_j12.push(j12);
                    }
                }
                pq_both_range.push((b0, pq_both_y.len()));
                pq_ponly_range.push((p0, pq_ponly_y.len()));
                assert_ne!(d11, u32::MAX, "Missing PQ diagonal");
                pq_diag_j11.push(d11);
                pq_diag_j21.push(d21);
                pq_diag_j12.push(d12);
                pq_diag_j22.push(d22);
            } else {
                pv_bus_id.push(k);
                let b0 = pv_both_y.len();
                let p0 = pv_ponly_y.len();
                let mut d11 = u32::MAX;
                for y_ptr in start..end {
                    let i = y_row_indices[y_ptr];
                    if theta_pos[i].is_none() {
                        continue;
                    }
                    let j11 = y_to_theta_p[y_ptr];
                    if vm_pos[i].is_some() {
                        let j21 = y_to_theta_q[y_ptr];
                        pv_both_y.push(y_ptr as u32);
                        pv_both_j11.push(j11);
                        pv_both_j21.push(j21);
                    } else {
                        pv_ponly_y.push(y_ptr as u32);
                        pv_ponly_j11.push(j11);
                    }
                    if i == k {
                        d11 = j11;
                    }
                }
                pv_both_range.push((b0, pv_both_y.len()));
                pv_ponly_range.push((p0, pv_ponly_y.len()));
                assert_ne!(d11, u32::MAX, "Missing PV diagonal");
                pv_diag_j11.push(d11);
            }
        }

        Self {
            j_col_ptrs,
            j_row_indices,
            nnz_j,
            pq_bus_id,
            pq_both_range,
            pq_ponly_range,
            pq_both_y,
            pq_both_j11,
            pq_both_j21,
            pq_both_j12,
            pq_both_j22,
            pq_ponly_y,
            pq_ponly_j11,
            pq_ponly_j12,
            pq_diag_j11,
            pq_diag_j21,
            pq_diag_j12,
            pq_diag_j22,
            pv_bus_id,
            pv_both_range,
            pv_ponly_range,
            pv_both_y,
            pv_both_j11,
            pv_both_j21,
            pv_ponly_y,
            pv_ponly_j11,
            pv_diag_j11,
        }
    }

    /// Numeric fill with the EXACT same fused active-only derivative arithmetic
    /// and nodal-power S reuse as `fill_jacobian_v4`, using cached destination
    /// index arrays instead of contiguous prefix addressing.
    #[inline(always)]
    fn fill(
        &self,
        y_row_indices: &[usize],
        y_vals: &[Complex64],
        v: &[Complex64],
        v_norm: &[Complex64],
        scalc: &[Complex64],
        j_values: &mut [f64],
    ) {
        // PQ columns
        for idx in 0..self.pq_bus_id.len() {
            let k = self.pq_bus_id[idx];
            let ek = v[k].re;
            let fk = v[k].im;
            let enk = v_norm[k].re;
            let fnk = v_norm[k].im;
            let pk = scalc[k].re;
            let qk = scalc[k].im;
            let inv_vmag = 1.0 / (ek * enk + fk * fnk);

            let (b0, b1) = self.pq_both_range[idx];
            for t in b0..b1 {
                let y_ptr = self.pq_both_y[t] as usize;
                let i = y_row_indices[y_ptr];
                let y_ik = y_vals[y_ptr];
                let va_re = y_ik.re * ek - y_ik.im * fk;
                let va_im = y_ik.re * fk + y_ik.im * ek;
                let ei = v[i].re;
                let fi = v[i].im;
                let vm_re = y_ik.re * enk - y_ik.im * fnk;
                let vm_im = y_ik.re * fnk + y_ik.im * enk;

                j_values[self.pq_both_j11[t] as usize] = fi * va_re - ei * va_im;
                j_values[self.pq_both_j21[t] as usize] = -(ei * va_re + fi * va_im);
                j_values[self.pq_both_j12[t] as usize] = ei * vm_re + fi * vm_im;
                j_values[self.pq_both_j22[t] as usize] = fi * vm_re - ei * vm_im;
            }

            let (p0, p1) = self.pq_ponly_range[idx];
            for t in p0..p1 {
                let y_ptr = self.pq_ponly_y[t] as usize;
                let i = y_row_indices[y_ptr];
                let y_ik = y_vals[y_ptr];
                let va_re = y_ik.re * ek - y_ik.im * fk;
                let va_im = y_ik.re * fk + y_ik.im * ek;
                let ei = v[i].re;
                let fi = v[i].im;
                let vm_re = y_ik.re * enk - y_ik.im * fnk;
                let vm_im = y_ik.re * fnk + y_ik.im * enk;

                j_values[self.pq_ponly_j11[t] as usize] = fi * va_re - ei * va_im;
                j_values[self.pq_ponly_j12[t] as usize] = ei * vm_re + fi * vm_im;
            }

            unsafe {
                *j_values.get_unchecked_mut(*self.pq_diag_j11.get_unchecked(idx) as usize) += -qk;
                *j_values.get_unchecked_mut(*self.pq_diag_j21.get_unchecked(idx) as usize) += pk;
                *j_values.get_unchecked_mut(*self.pq_diag_j12.get_unchecked(idx) as usize) +=
                    pk * inv_vmag;
                *j_values.get_unchecked_mut(*self.pq_diag_j22.get_unchecked(idx) as usize) +=
                    qk * inv_vmag;
            }
        }

        // PV columns
        for idx in 0..self.pv_bus_id.len() {
            let k = self.pv_bus_id[idx];
            let ek = v[k].re;
            let fk = v[k].im;
            let qk = scalc[k].im;

            let (b0, b1) = self.pv_both_range[idx];
            for t in b0..b1 {
                let y_ptr = self.pv_both_y[t] as usize;
                let i = y_row_indices[y_ptr];
                let y_ik = y_vals[y_ptr];
                let va_re = y_ik.re * ek - y_ik.im * fk;
                let va_im = y_ik.re * fk + y_ik.im * ek;
                let ei = v[i].re;
                let fi = v[i].im;

                j_values[self.pv_both_j11[t] as usize] = fi * va_re - ei * va_im;
                j_values[self.pv_both_j21[t] as usize] = -(ei * va_re + fi * va_im);
            }

            let (p0, p1) = self.pv_ponly_range[idx];
            for t in p0..p1 {
                let y_ptr = self.pv_ponly_y[t] as usize;
                let i = y_row_indices[y_ptr];
                let y_ik = y_vals[y_ptr];
                let va_re = y_ik.re * ek - y_ik.im * fk;
                let va_im = y_ik.re * fk + y_ik.im * ek;
                let ei = v[i].re;
                let fi = v[i].im;

                j_values[self.pv_ponly_j11[t] as usize] = fi * va_re - ei * va_im;
            }

            unsafe {
                *j_values.get_unchecked_mut(*self.pv_diag_j11.get_unchecked(idx) as usize) += -qk;
            }
        }
    }
}

/// Complete Newton-Raphson solver using `CachedMapJacobian` and KLU (works on ANY bus ordering).
#[allow(clippy::too_many_arguments)]
fn solve_cached_map(
    y_csc: &CscMatrix<Complex64>,
    s_bus: &DVector<Complex64>,
    v_init: &DVector<Complex64>,
    active_buses: &[usize],
    pq_buses: &[usize],
    pattern: &CachedMapJacobian,
    solver: &mut KLUSolver,
    tol: f64,
    max_iter: usize,
) -> Result<(DVector<Complex64>, usize), (String, usize)> {
    let n = v_init.len();
    let a = active_buses.len();
    let q = pq_buses.len();
    let n_state = a + q;

    let mut v = v_init.clone();
    let mut v_m: Vec<f64> = v.iter().map(|z| z.norm()).collect();
    let mut v_a: Vec<f64> = v.iter().map(|z| z.arg()).collect();
    let mut v_norm: Vec<Complex64> = v
        .iter()
        .zip(&v_m)
        .map(|(z, &m)| if m > 0.0 { z / m } else { Complex64::new(1.0, 0.0) })
        .collect();

    let mut ibus = vec![Complex64::new(0.0, 0.0); n];
    let mut scalc = vec![Complex64::new(0.0, 0.0); n];
    let mut f_vec = vec![0.0_f64; n_state];
    let mut j_values = vec![0.0_f64; pattern.nnz_j];
    let mut col_ptrs = pattern.j_col_ptrs.clone();
    let mut row_idx = pattern.j_row_indices.clone();

    let mut iter = 0usize;
    loop {
        csc_matvec_and_scalc(
            y_csc.col_offsets(),
            y_csc.row_indices(),
            y_csc.values(),
            v.as_slice(),
            &mut ibus,
            &mut scalc,
        );
        let mut norm = 0.0_f64;
        for (idx, &b) in active_buses.iter().enumerate() {
            let val = scalc[b].re - s_bus[b].re;
            f_vec[idx] = val;
            if !val.is_finite() {
                norm = f64::NAN;
                break;
            }
            norm = norm.max(val.abs());
        }
        if norm.is_finite() {
            for (idx, &b) in pq_buses.iter().enumerate() {
                let val = scalc[b].im - s_bus[b].im;
                f_vec[a + idx] = val;
                if !val.is_finite() {
                    norm = f64::NAN;
                    break;
                }
                norm = norm.max(val.abs());
            }
        }
        if !norm.is_finite() {
            return Err(("NaN/Inf residual".into(), iter));
        }
        if norm < tol {
            return Ok((v, iter));
        }
        if iter >= max_iter {
            return Err((format!("did not converge (norm={norm:.2e})"), iter));
        }

        pattern.fill(
            y_csc.row_indices(),
            y_csc.values(),
            v.as_slice(),
            &v_norm,
            &scalc,
            &mut j_values,
        );
        solver
            .solve(&mut col_ptrs, &mut row_idx, &mut j_values, &mut f_vec, n_state)
            .map_err(|e| (e.to_string(), iter))?;

        for (idx, &b) in active_buses.iter().enumerate() {
            v_a[b] -= f_vec[idx];
        }
        for (idx, &b) in pq_buses.iter().enumerate() {
            v_m[b] -= f_vec[a + idx];
        }
        for &b in active_buses {
            let (s, c) = v_a[b].sin_cos();
            v_norm[b] = Complex64::new(c, s);
            v[b] = Complex64::new(v_m[b] * c, v_m[b] * s);
        }
        iter += 1;
    }
}

/// Measure `batches` batches of `repeats` iterations after warm-up; returns (mean_us, min_batch_us, max_batch_us).
fn bench_batches(batches: usize, repeats: usize, mut f: impl FnMut()) -> (f64, f64, f64) {
    for _ in 0..repeats.min(10).max(2) {
        f();
    }
    let mut sum = 0.0;
    let mut mn = f64::INFINITY;
    let mut mx = 0.0_f64;
    for _ in 0..batches {
        let t0 = Instant::now();
        for _ in 0..repeats {
            f();
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / repeats as f64;
        sum += us;
        mn = mn.min(us);
        mx = mx.max(us);
    }
    (sum / batches as f64, mn, mx)
}

// ─── EXPERIMENT 1: Comment 1 (Fairer V1 / Cached-Map vs Prefix Direct) ───────

#[test]
#[ignore = "TPWRS R2 Exp 1; run with --release --features klu (or klu_dyn) -- --ignored --nocapture"]
fn bench_tpwrs_r2_exp1_fair_v1() {
    println!("\n======================================================================");
    println!("TPWRS R2 — EXP 1 (Comment 1): Fairer V1 (Fused + Cached Map) vs V2");
    println!("======================================================================\n");
    const BATCHES: usize = 10;

    for (name, mat, repeats) in load_cases() {
        let n = mat.y_bus.ncols();
        let npq = mat.npq;
        let npv = mat.npv;
        let n_active = npq + npv;
        let n_ext = n - n_active;
        let nat = build_natural_system(&mat);

        // Build permuted identity maps for V1-map-perm (exact same Ybus & J pattern as V2)
        let perm_active: Vec<usize> = (0..n_active).collect();
        let perm_pq: Vec<usize> = (0..npq).collect();
        let perm_theta: Vec<Option<usize>> =
            (0..n).map(|i| if i < n_active { Some(i) } else { None }).collect();
        let perm_vm: Vec<Option<usize>> =
            (0..n).map(|i| if i < npq { Some(i) } else { None }).collect();

        // Warm-up solve to get iteration count & converged voltage
        let mut s_check = KLUSolver::default();
        let (v_conv, n_iter) = newton_pf(
            &mat.y_bus,
            &mat.s_bus,
            &mat.v_bus_init,
            npv,
            npq,
            Some(1e-6),
            Some(50),
            &mut s_check,
            None,
        )
        .expect("V2 solve failed");

        // Prepare patterns & verify exact numerical equivalence
        let v2_pat = V4JacobianCache::build_from_permuted(
            mat.y_bus.col_offsets(),
            mat.y_bus.row_indices(),
            npv,
            npq,
        );
        let map_perm = CachedMapJacobian::build(
            mat.y_bus.col_offsets(),
            mat.y_bus.row_indices(),
            &perm_active,
            &perm_pq,
            &perm_theta,
            &perm_vm,
        );
        let map_nat = CachedMapJacobian::build(
            nat.y_csc.col_offsets(),
            nat.y_csc.row_indices(),
            &nat.active_buses,
            &nat.pq_buses,
            &nat.theta_pos,
            &nat.vm_pos,
        );

        assert_eq!(v2_pat.j_col_ptrs, map_perm.j_col_ptrs, "{name}: col_ptrs mismatch");
        assert_eq!(v2_pat.j_row_indices, map_perm.j_row_indices, "{name}: row_idx mismatch");

        let v_norm_p: Vec<Complex64> = v_conv.iter().map(|z| z / z.norm()).collect();
        let mut ibus_p = vec![Complex64::new(0.0, 0.0); n];
        let mut scalc_p = vec![Complex64::new(0.0, 0.0); n];
        csc_matvec_and_scalc(
            mat.y_bus.col_offsets(),
            mat.y_bus.row_indices(),
            mat.y_bus.values(),
            v_conv.as_slice(),
            &mut ibus_p,
            &mut scalc_p,
        );

        let mut j_v2 = vec![0.0_f64; v2_pat.j_row_indices.len()];
        let mut j_mp = vec![0.0_f64; map_perm.nnz_j];
        fill_jacobian_v4::<false>(
            &mat.y_bus,
            v_conv.as_slice(),
            &v_norm_p,
            &scalc_p,
            &v2_pat.j_col_ptrs,
            &v2_pat.pq_ends,
            &v2_pat.active_ends,
            &v2_pat.diag_ptrs,
            npv,
            npq,
            &mut j_v2,
        );
        map_perm.fill(
            mat.y_bus.row_indices(),
            mat.y_bus.values(),
            v_conv.as_slice(),
            &v_norm_p,
            &scalc_p,
            &mut j_mp,
        );
        let max_j_diff = j_v2
            .iter()
            .zip(&j_mp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_j_diff < 1e-13,
            "{name}: V1-map-perm vs V2 Jacobian diff = {max_j_diff:.3e}"
        );

        // Verify natural V1-map full NR solve matches V2
        let mut s_nat = KLUSolver::default();
        let (v_nat_conv, it_nat) = solve_cached_map(
            &nat.y_csc,
            &nat.s_bus,
            &nat.v_init,
            &nat.active_buses,
            &nat.pq_buses,
            &map_nat,
            &mut s_nat,
            1e-6,
            50,
        )
        .expect("V1-map-nat solve failed");
        let v_diff_nat = (0..n)
            .map(|p| (v_conv[p] - v_nat_conv[mat.from_perm[p]]).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            v_diff_nat < 1e-10,
            "{name}: V1-map-nat voltage mismatch {v_diff_nat:.3e}"
        );

        // Natural-order voltage/scalc for V1-map-nat isolated fill timing
        let mut v_nat = DVector::zeros(n);
        for p in 0..n {
            v_nat[mat.from_perm[p]] = v_conv[p];
        }
        let v_norm_n: Vec<Complex64> = v_nat.iter().map(|z| z / z.norm()).collect();
        let mut ibus_n = vec![Complex64::new(0.0, 0.0); n];
        let mut scalc_n = vec![Complex64::new(0.0, 0.0); n];
        csc_matvec_and_scalc(
            nat.y_csc.col_offsets(),
            nat.y_csc.row_indices(),
            nat.y_csc.values(),
            v_nat.as_slice(),
            &mut ibus_n,
            &mut scalc_n,
        );
        let mut j_mn = vec![0.0_f64; map_nat.nnz_j];

        // ── (A) Cold First-Jacobian Construction (from CSR Ybus) ─────────────
        let (t_yperm, _, _) = bench_batches(BATCHES, repeats, || {
            let y = permute_csr_to_csc_sort_free(
                n,
                nat.y_csr.row_offsets(),
                nat.y_csr.col_indices(),
                nat.y_csr.values(),
                &mat.from_perm,
                &mat.to_perm,
            );
            black_box(y);
        });
        // Identity CSR->CSC conversion without permutation (for unpermuted V1-map-nat)
        let id_perm: Vec<usize> = (0..n).collect();
        let (t_ycsc_nat, _, _) = bench_batches(BATCHES, repeats, || {
            let y = permute_csr_to_csc_sort_free(
                n,
                nat.y_csr.row_offsets(),
                nat.y_csr.col_indices(),
                nat.y_csr.values(),
                &id_perm,
                &id_perm,
            );
            black_box(y);
        });

        let v_init_norm_p = mat.v_bus_init.map(|z| z / z.norm());

        let (t_cold_v0, _, _) = bench_batches(BATCHES, repeats, || {
            let (dm, da) = dSbus_dV_old(&mat.y_bus, &mat.v_bus_init, &v_init_norm_p);
            let j = build_jacobian(&dm, &da, npq, n_ext);
            black_box(j);
        });
        let (t_cold_v1, _, _) = bench_batches(BATCHES, repeats, || {
            let (dm, da) = dSbus_dV(&mat.y_bus, &mat.v_bus_init, &v_init_norm_p);
            let mut c: Option<V1Cache> = None;
            let j = build_jacobian_cached(&dm, &da, &mut c, npq, n_ext);
            black_box((j, c));
        });
        let (t_sym_map_nat, _, _) = bench_batches(BATCHES, repeats, || {
            let p = CachedMapJacobian::build(
                nat.y_csc.col_offsets(),
                nat.y_csc.row_indices(),
                &nat.active_buses,
                &nat.pq_buses,
                &nat.theta_pos,
                &nat.vm_pos,
            );
            black_box(p);
        });
        let (t_sym_map_perm, _, _) = bench_batches(BATCHES, repeats, || {
            let p = CachedMapJacobian::build(
                mat.y_bus.col_offsets(),
                mat.y_bus.row_indices(),
                &perm_active,
                &perm_pq,
                &perm_theta,
                &perm_vm,
            );
            black_box(p);
        });
        let (t_sym_v2, _, _) = bench_batches(BATCHES, repeats, || {
            let p = V4JacobianCache::build_from_permuted(
                mat.y_bus.col_offsets(),
                mat.y_bus.row_indices(),
                npv,
                npq,
            );
            black_box(p);
        });

        // ── (B) Warm Per-Iteration Isolated Assembly ─────────────────────────
        let v_conv_norm_dv = DVector::from_vec(v_norm_p.clone());
        let (t_iter_v0, _, _) = bench_batches(BATCHES, repeats, || {
            let (dm, da) = dSbus_dV_old(&mat.y_bus, &v_conv, &v_conv_norm_dv);
            let j = build_jacobian(&dm, &da, npq, n_ext);
            black_box(j);
        });
        let mut v1_cache: Option<V1Cache> = None;
        let (t_iter_v1, _, _) = bench_batches(BATCHES, repeats, || {
            let (dm, da) = dSbus_dV(&mat.y_bus, &v_conv, &v_conv_norm_dv);
            let j = build_jacobian_cached(&dm, &da, &mut v1_cache, npq, n_ext);
            black_box(j);
        });
        let (t_iter_map_nat, _, _) = bench_batches(BATCHES, repeats, || {
            map_nat.fill(
                nat.y_csc.row_indices(),
                nat.y_csc.values(),
                v_nat.as_slice(),
                &v_norm_n,
                &scalc_n,
                &mut j_mn,
            );
            black_box(&j_mn);
        });
        let (t_iter_map_perm, _, _) = bench_batches(BATCHES, repeats, || {
            map_perm.fill(
                mat.y_bus.row_indices(),
                mat.y_bus.values(),
                v_conv.as_slice(),
                &v_norm_p,
                &scalc_p,
                &mut j_mp,
            );
            black_box(&j_mp);
        });
        let (t_iter_v2, _, _) = bench_batches(BATCHES, repeats, || {
            fill_jacobian_v4::<false>(
                &mat.y_bus,
                v_conv.as_slice(),
                &v_norm_p,
                &scalc_p,
                &v2_pat.j_col_ptrs,
                &v2_pat.pq_ends,
                &v2_pat.active_ends,
                &v2_pat.diag_ptrs,
                npv,
                npq,
                &mut j_v2,
            );
            black_box(&j_v2);
        });
        let (t_scalc, _, _) = bench_batches(BATCHES, repeats, || {
            csc_matvec_and_scalc(
                mat.y_bus.col_offsets(),
                mat.y_bus.row_indices(),
                mat.y_bus.values(),
                v_conv.as_slice(),
                &mut ibus_p,
                &mut scalc_p,
            );
            black_box(&scalc_p);
        });

        // ── (C) Complete Iteration-Loop Solve (shared KLU, reused symbolic) ──
        let solve_reps = (repeats / 3).max(10);
        let mut s_v0 = KLUSolver::default();
        let (t_solve_v0, _, _) = bench_batches(BATCHES, solve_reps, || {
            let r = newton_pf_v0(
                &mat.y_bus, &mat.s_bus, &mat.v_bus_init, npv, npq, Some(1e-6), Some(50), &mut s_v0,
            );
            black_box(r).unwrap();
        });
        let mut s_v1 = KLUSolver::default();
        let (t_solve_v1, _, _) = bench_batches(BATCHES, solve_reps, || {
            let r = newton_pf_old(
                &mat.y_bus, &mat.s_bus, &mat.v_bus_init, npv, npq, Some(1e-6), Some(50), &mut s_v1,
            );
            black_box(r).unwrap();
        });
        let mut s_mn = KLUSolver::default();
        let (t_solve_map_nat, _, _) = bench_batches(BATCHES, solve_reps, || {
            let r = solve_cached_map(
                &nat.y_csc,
                &nat.s_bus,
                &nat.v_init,
                &nat.active_buses,
                &nat.pq_buses,
                &map_nat,
                &mut s_mn,
                1e-6,
                50,
            );
            black_box(r).unwrap();
        });
        let mut s_mp = KLUSolver::default();
        let (t_solve_map_perm, _, _) = bench_batches(BATCHES, solve_reps, || {
            let r = solve_cached_map(
                &mat.y_bus,
                &mat.s_bus,
                &mat.v_bus_init,
                &perm_active,
                &perm_pq,
                &map_perm,
                &mut s_mp,
                1e-6,
                50,
            );
            black_box(r).unwrap();
        });
        let mut s_v2 = KLUSolver::default();
        let mut v2_cache = crate::basic::newtonpf::NewtonCache::default();
        let (t_solve_v2, _, _) = bench_batches(BATCHES, solve_reps, || {
            let r = newton_pf(
                &mat.y_bus,
                &mat.s_bus,
                &mat.v_bus_init,
                npv,
                npq,
                Some(1e-6),
                Some(50),
                &mut s_v2,
                Some(&mut v2_cache),
            );
            black_box(r).unwrap();
        });

        // Estimate cold first-Jacobian totals (CSR->CSC + sym + first fill + scalc where needed)
        let cold_v0_tot = t_yperm + t_cold_v0;
        let cold_v1_tot = t_yperm + t_cold_v1;
        let cold_map_nat_tot = t_ycsc_nat + t_sym_map_nat + t_scalc + t_iter_map_nat;
        let cold_map_perm_tot = t_yperm + t_sym_map_perm + t_scalc + t_iter_map_perm;
        let cold_v2_tot = t_yperm + t_sym_v2 + t_scalc + t_iter_v2;

        // Memory footprint of cached map vs V2 prefix cache (bytes)
        let map_bytes = (map_nat.pq_both_y.len() * 5
            + map_nat.pq_ponly_y.len() * 3
            + map_nat.pv_both_y.len() * 3
            + map_nat.pv_ponly_y.len() * 2)
            * std::mem::size_of::<u32>()
            + (map_nat.pq_diag_j11.len() * 4 + map_nat.pv_diag_j11.len())
                * std::mem::size_of::<u32>();
        let v2_meta_bytes =
            (v2_pat.pq_ends.len() + v2_pat.active_ends.len() + v2_pat.diag_ptrs.len())
                * std::mem::size_of::<usize>();

        println!(
            "--- {name} (n={n}, npq={npq}, npv={npv}, nnz(Y)={}, nnz(J)={}, iters={n_iter}/{it_nat}) ---",
            mat.y_bus.nnz(),
            v2_pat.j_row_indices.len()
        );
        println!("  [Verify] max |J_V1map_perm - J_V2| = {max_j_diff:.2e}, max |V_nat - V_V2| = {v_diff_nat:.2e}");
        println!(
            "  [Meta Memory] V1-map dest tables = {:.1} KB  vs  V2 prefix metadata = {:.1} KB ({:.1}x smaller)",
            map_bytes as f64 / 1024.0,
            v2_meta_bytes as f64 / 1024.0,
            map_bytes as f64 / v2_meta_bytes as f64
        );
        println!("  [Cold 1st Jacobian (us)]");
        println!(
            "    V0 (MATPOWER)      : perm={:7.2}  sym/fill={:8.2}  total={:8.2}  ({:.2}x vs V2)",
            t_yperm, t_cold_v0, cold_v0_tot, cold_v0_tot / cold_v2_tot
        );
        println!(
            "    V1 (3-step)        : perm={:7.2}  sym/fill={:8.2}  total={:8.2}  ({:.2}x vs V2)",
            t_yperm, t_cold_v1, cold_v1_tot, cold_v1_tot / cold_v2_tot
        );
        println!(
            "    V1-map (natural)   : conv={:7.2}  sym_map ={:8.2}  S+fill={:7.2}  total={:8.2}  ({:.2}x vs V2; sym {:.2}x)",
            t_ycsc_nat,
            t_sym_map_nat,
            t_scalc + t_iter_map_nat,
            cold_map_nat_tot,
            cold_map_nat_tot / cold_v2_tot,
            t_sym_map_nat / t_sym_v2
        );
        println!(
            "    V1-map (permuted)  : perm={:7.2}  sym_map ={:8.2}  S+fill={:7.2}  total={:8.2}  ({:.2}x vs V2; sym {:.2}x)",
            t_yperm,
            t_sym_map_perm,
            t_scalc + t_iter_map_perm,
            cold_map_perm_tot,
            cold_map_perm_tot / cold_v2_tot,
            t_sym_map_perm / t_sym_v2
        );
        println!(
            "    V2 (Proposed)      : perm={:7.2}  sym_pref={:8.2}  S+fill={:7.2}  total={:8.2}  (1.00x)",
            t_yperm,
            t_sym_v2,
            t_scalc + t_iter_v2,
            cold_v2_tot
        );

        println!("  [Warm Per-Iteration Fill (us) & Total over {n_iter} iters (ms)]");
        println!("    S_calc alone       : {:8.3} us/iter", t_scalc);
        for (lbl, t_it, t_slv) in [
            ("V0 (MATPOWER)    ", t_iter_v0, t_solve_v0),
            ("V1 (3-step)      ", t_iter_v1, t_solve_v1),
            ("V1-map (natural) ", t_iter_map_nat, t_solve_map_nat),
            ("V1-map (permuted)", t_iter_map_perm, t_solve_map_perm),
            ("V2 (Proposed)    ", t_iter_v2, t_solve_v2),
        ] {
            println!(
                "    {lbl}: {:8.3} us/iter  ({:6.2}x) | {n_iter}-iter J={:7.4} ms | full solve={:7.4} ms ({:5.2}x)",
                t_it,
                t_it / t_iter_v2,
                t_it * n_iter as f64 / 1000.0,
                t_slv / 1000.0,
                t_slv / t_solve_v2
            );
        }
        println!();
    }
}

// ─── EXPERIMENT 2: Comment 3 (Pure Solver Dynamic Sequences, ZERO ECS) ───────

#[test]
#[ignore = "TPWRS R2 Exp 2; run with --release --features klu (or klu_dyn) -- --ignored --nocapture"]
fn bench_tpwrs_r2_exp2_dynamic_sequences() {
    println!("\n======================================================================");
    println!("TPWRS R2 — EXP 2 (Comment 3): Pure Solver Dynamic Sequences (Zero ECS)");
    println!("======================================================================\n");

    for (name, mat, _) in load_cases() {
        if name == "IEEE 39" {
            continue;
        }
        let n = mat.y_bus.ncols();
        let npq = mat.npq;
        let npv = mat.npv;
        let n_active = npq + npv;
        let nat = build_natural_system(&mat);

        // Base solve
        let mut base_klu = KLUSolver::default();
        let mut base_cache = crate::basic::newtonpf::NewtonCache::default();
        let (v_base, base_it) = newton_pf(
            &mat.y_bus,
            &mat.s_bus,
            &mat.v_bus_init,
            npv,
            npq,
            Some(1e-6),
            Some(50),
            &mut base_klu,
            Some(&mut base_cache),
        )
        .expect("Base solve failed");

        // Find real non-islanding off-diagonal pairs (r < c) in permuted Ybus
        let cp = mat.y_bus.col_offsets();
        let ri = mat.y_bus.row_indices();
        let vals = mat.y_bus.values();
        let mut candidates: Vec<(usize, usize, usize, usize, usize, usize, Complex64)> = Vec::new();
        for c in 0..n_active {
            for p in cp[c]..cp[c + 1] {
                let r = ri[p];
                if r < c && r < n_active && vals[p].norm() > 1e-6 {
                    // Find symmetric (c, r), diagonal (r, r), diagonal (c, c)
                    let p_ji = cp[r] + ri[cp[r]..cp[r + 1]].binary_search(&c).unwrap_or(usize::MAX);
                    let p_rr = cp[r] + ri[cp[r]..cp[r + 1]].binary_search(&r).unwrap_or(usize::MAX);
                    let p_cc = cp[c] + ri[cp[c]..cp[c + 1]].binary_search(&c).unwrap_or(usize::MAX);
                    if p_ji < vals.len() && p_rr < vals.len() && p_cc < vals.len() {
                        // Simple π-branch series admittance y_series = -Y_rc
                        let y_ser = -vals[p];
                        // Ensure remaining diagonal stays non-tiny (avoid islanding)
                        if (vals[p_rr] - y_ser).norm() > 0.1 && (vals[p_cc] - y_ser).norm() > 0.1 {
                            candidates.push((r, c, p, p_ji, p_rr, p_cc, y_ser));
                        }
                    }
                }
            }
        }

        // Filter up to 50 converging outages
        let mut y_work = mat.y_bus.clone();
        let mut valid_outages = Vec::new();
        for cand in candidates.into_iter().take(200) {
            let (_r, _c, p_ij, p_ji, p_rr, p_cc, y_ser) = cand;
            let orig = [
                y_work.values()[p_ij],
                y_work.values()[p_ji],
                y_work.values()[p_rr],
                y_work.values()[p_cc],
            ];
            {
                let v = y_work.values_mut();
                v[p_ij] = Complex64::new(0.0, 0.0);
                v[p_ji] = Complex64::new(0.0, 0.0);
                v[p_rr] -= y_ser;
                v[p_cc] -= y_ser;
            }
            if newton_pf(
                &y_work,
                &mat.s_bus,
                &v_base,
                npv,
                npq,
                Some(1e-6),
                Some(20),
                &mut base_klu,
                Some(&mut base_cache),
            )
            .is_ok()
            {
                valid_outages.push(cand);
            }
            {
                let v = y_work.values_mut();
                v[p_ij] = orig[0];
                v[p_ji] = orig[1];
                v[p_rr] = orig[2];
                v[p_cc] = orig[3];
            }
            if valid_outages.len() >= 50 {
                break;
            }
        }

        // ── (A) N-1 Pattern-Preserving Outage Sequence (0 symbolic rebuilds) ─
        let mut total_patch_us = 0.0;
        let mut total_solve_us = 0.0;
        let mut total_iters = 0usize;
        let reps = 5usize;
        for _ in 0..reps {
            for &(_r, _c, p_ij, p_ji, p_rr, p_cc, y_ser) in &valid_outages {
                let t0 = Instant::now();
                let orig = [
                    y_work.values()[p_ij],
                    y_work.values()[p_ji],
                    y_work.values()[p_rr],
                    y_work.values()[p_cc],
                ];
                {
                    let v = y_work.values_mut();
                    v[p_ij] = Complex64::new(0.0, 0.0);
                    v[p_ji] = Complex64::new(0.0, 0.0);
                    v[p_rr] -= y_ser;
                    v[p_cc] -= y_ser;
                }
                let t1 = Instant::now();
                let (_, it) = newton_pf(
                    &y_work,
                    &mat.s_bus,
                    &v_base,
                    npv,
                    npq,
                    Some(1e-6),
                    Some(20),
                    &mut base_klu,
                    Some(&mut base_cache),
                )
                .unwrap();
                let t2 = Instant::now();
                {
                    let v = y_work.values_mut();
                    v[p_ij] = orig[0];
                    v[p_ji] = orig[1];
                    v[p_rr] = orig[2];
                    v[p_cc] = orig[3];
                }
                let t3 = Instant::now();
                total_patch_us += ((t1 - t0) + (t3 - t2)).as_secs_f64() * 1e6;
                total_solve_us += (t2 - t1).as_secs_f64() * 1e6;
                total_iters += it;
            }
        }
        let n_runs = (valid_outages.len() * reps) as f64;

        // ── (B) Structural Topology-Change Sequence (dropped entries -> full rebuild) ─
        let topo_cases: Vec<_> = valid_outages.iter().take(10).copied().collect();
        let mut topo_perm_us = 0.0;
        let mut topo_jsym_us = 0.0;
        let mut topo_solve_us = 0.0;
        let mut topo_iters = 0usize;
        for &cand in &topo_cases {
            let (r_p, c_p, _, _, _, _, y_ser) = cand;
            let r_nat = mat.from_perm[r_p];
            let c_nat = mat.from_perm[c_p];
            // Build modified natural CSR with (r_nat, c_nat) & (c_nat, r_nat) structurally removed
            let mut coo = CooMatrix::new(n, n);
            for (r, c, &val) in nat.y_csr.triplet_iter() {
                if (r == r_nat && c == c_nat) || (r == c_nat && c == r_nat) {
                    continue;
                }
                let new_val = if (r == r_nat && c == r_nat) || (r == c_nat && c == c_nat) {
                    val - y_ser
                } else {
                    val
                };
                coo.push(r, c, new_val);
            }
            let mod_csr = CsrMatrix::from(&coo);

            for _ in 0..reps {
                let t0 = Instant::now();
                let y_new = permute_csr_to_csc_sort_free(
                    n,
                    mod_csr.row_offsets(),
                    mod_csr.col_indices(),
                    mod_csr.values(),
                    &mat.from_perm,
                    &mat.to_perm,
                );
                let t1 = Instant::now();
                let pat = V4JacobianCache::build_from_permuted(
                    y_new.col_offsets(),
                    y_new.row_indices(),
                    npv,
                    npq,
                );
                let t2 = Instant::now();
                let mut cache = crate::basic::newtonpf::NewtonCache {
                    npv,
                    npq,
                    j_values: vec![0.0; pat.j_row_indices.len()],
                    j_pattern: Some(pat),
                    ibus: DVector::zeros(n),
                    F: DVector::zeros(npv + 2 * npq),
                    s_calc: DVector::zeros(n),
                    v_m: DVector::zeros(0),
                    v_a: DVector::zeros(0),
                };
                let mut klu = KLUSolver::default();
                let (_, it) = newton_pf(
                    &y_new,
                    &mat.s_bus,
                    &v_base,
                    npv,
                    npq,
                    Some(1e-6),
                    Some(20),
                    &mut klu,
                    Some(&mut cache),
                )
                .unwrap();
                let t3 = Instant::now();
                topo_perm_us += (t1 - t0).as_secs_f64() * 1e6;
                topo_jsym_us += (t2 - t1).as_secs_f64() * 1e6;
                topo_solve_us += (t3 - t2).as_secs_f64() * 1e6;
                topo_iters += it;
            }
        }
        let n_topo = (topo_cases.len() * reps) as f64;

        // ── (C) Pure Solver-Level PV-to-PQ Bus-Type Switching (ZERO ECS) ─────
        // Simulate a 3-event outer Q-limit cascade converting 1, +4, +10 PV buses to PQ
        let mut ibus_b = vec![Complex64::new(0.0, 0.0); n];
        let mut scalc_b = vec![Complex64::new(0.0, 0.0); n];
        csc_matvec_and_scalc(
            mat.y_bus.col_offsets(),
            mat.y_bus.row_indices(),
            mat.y_bus.values(),
            v_base.as_slice(),
            &mut ibus_b,
            &mut scalc_b,
        );
        // Rank PV buses by |Q_calc| descending
        let mut pv_ranked: Vec<(usize, f64)> = (npq..n_active)
            .map(|p| (mat.from_perm[p], scalc_b[p].im))
            .collect();
        pv_ranked.sort_by(|a, b| b.1.abs().partial_cmp(&a.1.abs()).unwrap());

        let mut sw_perm_us = 0.0;
        let mut sw_jsym_us = 0.0;
        let mut sw_solve_us = 0.0;
        let mut sw_events = 0usize;
        let mut sw_iters = 0usize;
        let steps = [1usize, 5, 15].into_iter().filter(|&m| m < npv).collect::<Vec<_>>();
        for &m in &steps {
            // New bus partition: move top-m PV buses into PQ, clamp their Q at 0.85 * Q_base
            let switched: Vec<usize> = pv_ranked.iter().take(m).map(|&(b, _)| b).collect();
            let mut new_pq = nat.pq_buses.clone();
            let mut new_pv = Vec::new();
            for &b in &nat.pv_buses {
                if switched.contains(&b) {
                    new_pq.push(b);
                } else {
                    new_pv.push(b);
                }
            }
            let new_npq = new_pq.len();
            let new_npv = new_pv.len();
            let mut from_p = Vec::with_capacity(n);
            from_p.extend_from_slice(&new_pq);
            from_p.extend_from_slice(&new_pv);
            from_p.extend_from_slice(&nat.slack_buses);
            let mut to_p = vec![0usize; n];
            for (new_i, &old_i) in from_p.iter().enumerate() {
                to_p[old_i] = new_i;
            }
            let mut s_new = DVector::zeros(n);
            let mut v_warm = DVector::zeros(n);
            for (new_i, &old_i) in from_p.iter().enumerate() {
                s_new[new_i] = nat.s_bus[old_i];
                v_warm[new_i] = v_base[mat.to_perm[old_i]];
            }
            for &(b, q_base) in pv_ranked.iter().take(m) {
                let ni = to_p[b];
                s_new[ni].im = 0.85 * q_base;
            }

            for _ in 0..reps {
                let t0 = Instant::now();
                let y_new = permute_csr_to_csc_sort_free(
                    n,
                    nat.y_csr.row_offsets(),
                    nat.y_csr.col_indices(),
                    nat.y_csr.values(),
                    &from_p,
                    &to_p,
                );
                let t1 = Instant::now();
                let pat = V4JacobianCache::build_from_permuted(
                    y_new.col_offsets(),
                    y_new.row_indices(),
                    new_npv,
                    new_npq,
                );
                let t2 = Instant::now();
                let mut cache = crate::basic::newtonpf::NewtonCache {
                    npv: new_npv,
                    npq: new_npq,
                    j_values: vec![0.0; pat.j_row_indices.len()],
                    j_pattern: Some(pat),
                    ibus: DVector::zeros(n),
                    F: DVector::zeros(new_npv + 2 * new_npq),
                    s_calc: DVector::zeros(n),
                    v_m: DVector::zeros(0),
                    v_a: DVector::zeros(0),
                };
                let mut klu = KLUSolver::default();
                let (_, it) = newton_pf(
                    &y_new,
                    &s_new,
                    &v_warm,
                    new_npv,
                    new_npq,
                    Some(1e-6),
                    Some(25),
                    &mut klu,
                    Some(&mut cache),
                )
                .expect("PV-to-PQ solve failed");
                let t3 = Instant::now();
                sw_perm_us += (t1 - t0).as_secs_f64() * 1e6;
                sw_jsym_us += (t2 - t1).as_secs_f64() * 1e6;
                sw_solve_us += (t3 - t2).as_secs_f64() * 1e6;
                sw_iters += it;
                sw_events += 1;
            }
        }
        let n_sw = sw_events as f64;

        println!("--- {name} (base iters={base_it}) ---");
        println!(
            "  [A] N-1 Fixed-Pattern Outages ({} outages, 0 sym rebuilds): patch={:.3} us | solve={:.3} ms | mean_iters={:.2}",
            valid_outages.len(),
            total_patch_us / n_runs,
            (total_solve_us / n_runs) / 1000.0,
            total_iters as f64 / n_runs
        );
        let topo_tot = (topo_perm_us + topo_jsym_us + topo_solve_us) / n_topo;
        let topo_sym_share = 100.0 * (topo_perm_us + topo_jsym_us) / (topo_perm_us + topo_jsym_us + topo_solve_us);
        println!(
            "  [B] Structural Topology Change ({} edits, full rebuild): Yperm={:.3} ms | Alg1={:.3} ms | KLU+NR={:.3} ms | total={:.3} ms | sym_share={:.2}% | mean_iters={:.2}",
            topo_cases.len(),
            (topo_perm_us / n_topo) / 1000.0,
            (topo_jsym_us / n_topo) / 1000.0,
            (topo_solve_us / n_topo) / 1000.0,
            topo_tot / 1000.0,
            topo_sym_share,
            topo_iters as f64 / n_topo
        );
        if sw_events > 0 {
            let sw_tot = (sw_perm_us + sw_jsym_us + sw_solve_us) / n_sw;
            let sw_sym_share = 100.0 * (sw_perm_us + sw_jsym_us) / (sw_perm_us + sw_jsym_us + sw_solve_us);
            println!(
                "  [C] Pure-Solver PV->PQ Switch ({:?} buses, zero ECS): Yperm={:.3} ms | Alg1={:.3} ms | KLU+NR={:.3} ms | total={:.3} ms | sym_share={:.2}% | mean_iters={:.2}",
                steps,
                (sw_perm_us / n_sw) / 1000.0,
                (sw_jsym_us / n_sw) / 1000.0,
                (sw_solve_us / n_sw) / 1000.0,
                sw_tot / 1000.0,
                sw_sym_share,
                sw_iters as f64 / n_sw
            );
        }
        println!();
    }
}

// ─── EXPERIMENT 3: Comment 5 (Stressed Cases: Backward Error, Fill-in, Conv) ─

struct Diagnostics {
    converged: bool,
    iters: usize,
    final_mis: f64,
    min_vm: f64,
    max_bwd_err: f64,
    lnz: usize,
    unz: usize,
    nzoff: usize,
    nblocks: usize,
    refactor_fallbacks: usize,
    v: DVector<Complex64>,
    j0_vals: Vec<f64>,
}

/// Compute ||J * dx - rhs||_inf / (||J||_inf * ||dx||_inf + ||rhs||_inf)
fn backward_error_inf(
    n: usize,
    col_ptrs: &[usize],
    row_idx: &[usize],
    vals: &[f64],
    dx: &[f64],
    rhs: &[f64],
) -> f64 {
    let mut res = vec![0.0_f64; n];
    let mut row_abs_sum = vec![0.0_f64; n];
    for c in 0..n {
        let xc = dx[c];
        for p in col_ptrs[c]..col_ptrs[c + 1] {
            let r = row_idx[p];
            let a = vals[p];
            res[r] += a * xc;
            row_abs_sum[r] += a.abs();
        }
    }
    let j_inf = row_abs_sum.into_iter().fold(0.0_f64, f64::max);
    let dx_inf = dx.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    let rhs_inf = rhs.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    let err_inf = res
        .iter()
        .zip(rhs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let denom = j_inf * dx_inf + rhs_inf;
    if denom > 0.0 { err_inf / denom } else { 0.0 }
}

/// Solve with full KLU diagnostics on either unpermuted (`CachedMapJacobian`) or
/// `[PQ|PV|slack]`-permuted (`V4JacobianCache` + `fill_jacobian_v4`).
#[allow(clippy::too_many_arguments)]
fn run_diagnosed_nr(
    y_csc: &CscMatrix<Complex64>,
    s_bus: &DVector<Complex64>,
    v_init: &DVector<Complex64>,
    active_buses: &[usize],
    pq_buses: &[usize],
    use_v2_prefix: bool,
    npv: usize,
    npq: usize,
    theta_pos: &[Option<usize>],
    vm_pos: &[Option<usize>],
    tol: f64,
    max_iter: usize,
) -> Diagnostics {
    let n = v_init.len();
    let a = active_buses.len();
    let q = pq_buses.len();
    let n_state = a + q;

    let v2_pat = if use_v2_prefix {
        Some(V4JacobianCache::build_from_permuted(
            y_csc.col_offsets(),
            y_csc.row_indices(),
            npv,
            npq,
        ))
    } else {
        None
    };
    let map_pat = if !use_v2_prefix {
        Some(CachedMapJacobian::build(
            y_csc.col_offsets(),
            y_csc.row_indices(),
            active_buses,
            pq_buses,
            theta_pos,
            vm_pos,
        ))
    } else {
        None
    };

    let (col_ptrs, row_idx, nnz_j) = if let Some(ref p) = v2_pat {
        (p.j_col_ptrs.clone(), p.j_row_indices.clone(), p.j_row_indices.len())
    } else {
        let p = map_pat.as_ref().unwrap();
        (p.j_col_ptrs.clone(), p.j_row_indices.clone(), p.nnz_j)
    };

    let mut v = v_init.clone();
    let mut v_m: Vec<f64> = v.iter().map(|z| z.norm()).collect();
    let mut v_a: Vec<f64> = v.iter().map(|z| z.arg()).collect();
    let mut v_norm: Vec<Complex64> = v
        .iter()
        .zip(&v_m)
        .map(|(z, &m)| if m > 0.0 { z / m } else { Complex64::new(1.0, 0.0) })
        .collect();
    let mut ibus = vec![Complex64::new(0.0, 0.0); n];
    let mut scalc = vec![Complex64::new(0.0, 0.0); n];
    let mut f_vec = vec![0.0_f64; n_state];
    let mut j_values = vec![0.0_f64; nnz_j];
    let mut j0_vals = Vec::new();

    let mut klu = KLUSolver::default();
    let mut ap_i64: Vec<i64> = col_ptrs.iter().map(|&x| x as i64).collect();
    let mut ai_i64: Vec<i64> = row_idx.iter().map(|&x| x as i64).collect();
    let mut iter = 0usize;
    let mut max_bwd_err = 0.0_f64;
    let mut refactor_fallbacks = 0usize;
    let mut converged = false;
    let mut final_mis;

    loop {
        csc_matvec_and_scalc(
            y_csc.col_offsets(),
            y_csc.row_indices(),
            y_csc.values(),
            v.as_slice(),
            &mut ibus,
            &mut scalc,
        );
        let mut norm = 0.0_f64;
        for (idx, &b) in active_buses.iter().enumerate() {
            let val = scalc[b].re - s_bus[b].re;
            f_vec[idx] = val;
            if !val.is_finite() {
                norm = f64::NAN;
                break;
            }
            norm = norm.max(val.abs());
        }
        if norm.is_finite() {
            for (idx, &b) in pq_buses.iter().enumerate() {
                let val = scalc[b].im - s_bus[b].im;
                f_vec[a + idx] = val;
                if !val.is_finite() {
                    norm = f64::NAN;
                    break;
                }
                norm = norm.max(val.abs());
            }
        }
        final_mis = norm;
        if !norm.is_finite() {
            break;
        }
        if norm < tol {
            converged = true;
            break;
        }
        if iter >= max_iter {
            break;
        }

        if let Some(ref p) = v2_pat {
            fill_jacobian_v4::<false>(
                y_csc,
                v.as_slice(),
                &v_norm,
                &scalc,
                &p.j_col_ptrs,
                &p.pq_ends,
                &p.active_ends,
                &p.diag_ptrs,
                npv,
                npq,
                &mut j_values,
            );
        } else {
            map_pat.as_ref().unwrap().fill(
                y_csc.row_indices(),
                y_csc.values(),
                v.as_slice(),
                &v_norm,
                &scalc,
                &mut j_values,
            );
        }
        if iter == 0 {
            j0_vals = j_values.clone();
        }

        let rhs = f_vec.clone();
        let status = unsafe {
            if klu.0.symbolic.is_null() {
                klu.0.solve_sym(ap_i64.as_mut_ptr(), ai_i64.as_mut_ptr(), n_state as i64);
            }
            let mut st = if klu.0.numeric.is_null() {
                klu.0.factor(ap_i64.as_mut_ptr(), ai_i64.as_mut_ptr(), j_values.as_mut_ptr())
            } else {
                let r = klu.0.refactor(
                    ap_i64.as_mut_ptr(),
                    ai_i64.as_mut_ptr(),
                    j_values.as_mut_ptr(),
                    n_state as i64,
                );
                if r != 0 {
                    refactor_fallbacks += 1;
                    klu.0.factor(ap_i64.as_mut_ptr(), ai_i64.as_mut_ptr(), j_values.as_mut_ptr())
                } else {
                    0
                }
            };
            st |= klu.0.solve(f_vec.as_mut_ptr(), n_state as i64, 1);
            st
        };
        if status != 0 {
            break;
        }
        let bwd = backward_error_inf(n_state, &col_ptrs, &row_idx, &j_values, &f_vec, &rhs);
        max_bwd_err = max_bwd_err.max(bwd);

        for (idx, &b) in active_buses.iter().enumerate() {
            v_a[b] -= f_vec[idx];
        }
        for (idx, &b) in pq_buses.iter().enumerate() {
            v_m[b] -= f_vec[a + idx];
        }
        for &b in active_buses {
            let (s, c) = v_a[b].sin_cos();
            v_norm[b] = Complex64::new(c, s);
            v[b] = Complex64::new(v_m[b] * c, v_m[b] * s);
        }
        iter += 1;
    }

    let (lnz, unz, nzoff, nblocks) = unsafe {
        if !klu.0.numeric.is_null() {
            (
                (*klu.0.numeric).lnz as usize,
                (*klu.0.numeric).unz as usize,
                (*klu.0.numeric).nzoff as usize,
                (*klu.0.numeric).nblocks as usize,
            )
        } else {
            (0, 0, 0, 0)
        }
    };
    let min_vm = v.iter().map(|z| z.norm()).fold(f64::INFINITY, f64::min);

    Diagnostics {
        converged,
        iters: iter,
        final_mis,
        min_vm,
        max_bwd_err,
        lnz,
        unz,
        nzoff,
        nblocks,
        refactor_fallbacks,
        v,
        j0_vals,
    }
}

#[test]
#[ignore = "TPWRS R2 Exp 3; run with --release --features klu (or klu_dyn) -- --ignored --nocapture"]
fn bench_tpwrs_r2_exp3_stressed_accuracy() {
    println!("\n======================================================================");
    println!("TPWRS R2 — EXP 3 (Comment 5): Stressed Cases (Unpermuted vs Permuted)");
    println!("======================================================================\n");

    for (name, mat, _) in load_cases() {
        let n = mat.y_bus.ncols();
        let npq = mat.npq;
        let npv = mat.npv;
        let n_active = npq + npv;
        let nat = build_natural_system(&mat);

        // Find loading limit lambda_max via binary search on V2 (requiring physical finite V with min|V| > 0.3)
        let check_ok = |y: &CscMatrix<Complex64>, s: &DVector<Complex64>, vi: &DVector<Complex64>, npv_c: usize, npq_c: usize| -> bool {
            let mut k = KLUSolver::default();
            match newton_pf(y, s, vi, npv_c, npq_c, Some(1e-8), Some(20), &mut k, None) {
                Ok((v_sol, _)) => v_sol.iter().all(|z| z.is_finite() && z.norm() > 0.3 && z.norm() < 2.0),
                Err(_) => false,
            }
        };
        let mut lo = 1.0_f64;
        let mut hi = 1.25_f64;
        while check_ok(&mat.y_bus, &mat.s_bus.scale(hi), &mat.v_bus_init, npv, npq) && hi < 8.0 {
            lo = hi;
            hi *= 1.25;
        }
        for _ in 0..16 {
            let mid = 0.5 * (lo + hi);
            if check_ok(&mat.y_bus, &mat.s_bus.scale(mid), &mat.v_bus_init, npv, npq) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let lam_stress = (0.985 * lo).max(1.0);

        // Build permuted state maps for diagnostics
        let perm_active: Vec<usize> = (0..n_active).collect();
        let perm_pq: Vec<usize> = (0..npq).collect();
        let perm_theta: Vec<Option<usize>> =
            (0..n).map(|i| if i < n_active { Some(i) } else { None }).collect();
        let perm_vm: Vec<Option<usize>> =
            (0..n).map(|i| if i < npq { Some(i) } else { None }).collect();

        // Scenario 1: High-loading near voltage collapse (flat start, lambda = 0.985 * lambda_max)
        let s_nat_stress = nat.s_bus.scale(lam_stress);
        let s_perm_stress = mat.s_bus.scale(lam_stress);

        let d_orig = run_diagnosed_nr(
            &nat.y_csc,
            &s_nat_stress,
            &nat.v_init,
            &nat.active_buses,
            &nat.pq_buses,
            false,
            npv,
            npq,
            &nat.theta_pos,
            &nat.vm_pos,
            1e-8,
            40,
        );
        let d_perm = run_diagnosed_nr(
            &mat.y_bus,
            &s_perm_stress,
            &mat.v_bus_init,
            &perm_active,
            &perm_pq,
            true,
            npv,
            npq,
            &perm_theta,
            &perm_vm,
            1e-8,
            40,
        );

        // Compare entrywise Jacobian at iteration 0 (exact permutation matching)
        let map_nat = CachedMapJacobian::build(
            nat.y_csc.col_offsets(),
            nat.y_csc.row_indices(),
            &nat.active_buses,
            &nat.pq_buses,
            &nat.theta_pos,
            &nat.vm_pos,
        );
        let v2_pat = V4JacobianCache::build_from_permuted(
            mat.y_bus.col_offsets(),
            mat.y_bus.row_indices(),
            npv,
            npq,
        );
        // Map natural state index -> permuted state index
        let n_state = n_active + npq;
        let mut state_nat_to_perm = vec![0usize; n_state];
        for (l, &b) in nat.active_buses.iter().enumerate() {
            state_nat_to_perm[l] = mat.to_perm[b];
        }
        for (l, &b) in nat.pq_buses.iter().enumerate() {
            state_nat_to_perm[n_active + l] = n_active + mat.to_perm[b];
        }
        let mut max_j_abs = 0.0_f64;
        let mut max_j_scale = 1.0_f64;
        for c_nat in 0..n_state {
            let c_perm = state_nat_to_perm[c_nat];
            let p_start = v2_pat.j_col_ptrs[c_perm];
            let p_end = v2_pat.j_col_ptrs[c_perm + 1];
            let p_rows = &v2_pat.j_row_indices[p_start..p_end];
            for idx in map_nat.j_col_ptrs[c_nat]..map_nat.j_col_ptrs[c_nat + 1] {
                let r_nat = map_nat.j_row_indices[idx];
                let r_perm = state_nat_to_perm[r_nat];
                let pos = p_rows.binary_search(&r_perm).expect("J pattern mismatch");
                let a_val = d_orig.j0_vals[idx];
                let b_val = d_perm.j0_vals[p_start + pos];
                max_j_abs = max_j_abs.max((a_val - b_val).abs());
                max_j_scale = max_j_scale.max(a_val.abs());
            }
        }
        let v_diff = (0..n)
            .map(|p| (d_perm.v[p] - d_orig.v[mat.from_perm[p]]).norm())
            .fold(0.0_f64, f64::max);

        println!(
            "--- {name} | Stressed Voltage Collapse (lambda={lam_stress:.4}, lambda_max~{lo:.4}) ---"
        );
        println!(
            "  Jacobian entry diff (iter 0): max_abs={:.3e}  max_rel={:.3e}",
            max_j_abs,
            max_j_abs / max_j_scale
        );
        println!(
            "  Unpermuted : conv={} iters={:2} min|V|={:.4} mis={:.2e} max_bwd={:.2e} | KLU L+U={} (L={}, U={}, nzoff={}, nblk={}, fb={})",
            d_orig.converged,
            d_orig.iters,
            d_orig.min_vm,
            d_orig.final_mis,
            d_orig.max_bwd_err,
            d_orig.lnz + d_orig.unz,
            d_orig.lnz,
            d_orig.unz,
            d_orig.nzoff,
            d_orig.nblocks,
            d_orig.refactor_fallbacks
        );
        println!(
            "  Permuted V2: conv={} iters={:2} min|V|={:.4} mis={:.2e} max_bwd={:.2e} | KLU L+U={} (L={}, U={}, nzoff={}, nblk={}, fb={})",
            d_perm.converged,
            d_perm.iters,
            d_perm.min_vm,
            d_perm.final_mis,
            d_perm.max_bwd_err,
            d_perm.lnz + d_perm.unz,
            d_perm.lnz,
            d_perm.unz,
            d_perm.nzoff,
            d_perm.nblocks,
            d_perm.refactor_fallbacks
        );
        println!("  Max |V_perm - P*V_orig| = {:.3e}\n", v_diff);

        // Scenario 2: Post-Q-limit stressed case (top ~20% PV buses clamped to PQ + stressed load)
        let m_clamp = (npv / 5).max(1);
        let mut ibus_b = vec![Complex64::new(0.0, 0.0); n];
        let mut scalc_b = vec![Complex64::new(0.0, 0.0); n];
        let mut k0 = KLUSolver::default();
        let (v_base, _) = newton_pf(
            &mat.y_bus, &mat.s_bus, &mat.v_bus_init, npv, npq, Some(1e-8), Some(30), &mut k0, None,
        )
        .unwrap();
        csc_matvec_and_scalc(
            mat.y_bus.col_offsets(),
            mat.y_bus.row_indices(),
            mat.y_bus.values(),
            v_base.as_slice(),
            &mut ibus_b,
            &mut scalc_b,
        );
        let mut pv_ranked: Vec<(usize, f64)> = (npq..n_active)
            .map(|p| (mat.from_perm[p], scalc_b[p].im))
            .collect();
        pv_ranked.sort_by(|a, b| b.1.abs().partial_cmp(&a.1.abs()).unwrap());
        let clamped: Vec<(usize, f64)> = pv_ranked.into_iter().take(m_clamp).collect();

        let mut q_pq = nat.pq_buses.clone();
        let mut q_pv = Vec::new();
        let mut s_nat_q = nat.s_bus.clone();
        for &b in &nat.pv_buses {
            if let Some(&(_, qb)) = clamped.iter().find(|&&(cb, _)| cb == b) {
                q_pq.push(b);
                s_nat_q[b].im = 0.75 * qb;
            } else {
                q_pv.push(b);
            }
        }
        q_pq.sort_unstable();
        q_pv.sort_unstable();
        let mut q_active = Vec::with_capacity(n_active);
        q_active.extend_from_slice(&q_pq);
        q_active.extend_from_slice(&q_pv);
        q_active.sort_unstable();
        let mut q_theta = vec![None; n];
        for (idx, &b) in q_active.iter().enumerate() {
            q_theta[b] = Some(idx);
        }
        let mut q_vm = vec![None; n];
        for (idx, &b) in q_pq.iter().enumerate() {
            q_vm[b] = Some(idx);
        }

        let mut from_q = Vec::with_capacity(n);
        from_q.extend_from_slice(&q_pq);
        from_q.extend_from_slice(&q_pv);
        from_q.extend_from_slice(&nat.slack_buses);
        let mut to_q = vec![0usize; n];
        for (ni, &oi) in from_q.iter().enumerate() {
            to_q[oi] = ni;
        }
        let y_q_perm = permute_csr_to_csc_sort_free(
            n,
            nat.y_csr.row_offsets(),
            nat.y_csr.col_indices(),
            nat.y_csr.values(),
            &from_q,
            &to_q,
        );
        let mut s_perm_q = DVector::zeros(n);
        let mut v_perm_q = DVector::zeros(n);
        for (ni, &oi) in from_q.iter().enumerate() {
            s_perm_q[ni] = s_nat_q[oi];
            v_perm_q[ni] = nat.v_init[oi];
        }
        let q_npq = q_pq.len();
        let q_npv = q_pv.len();

        // Find stressed loading for Q-limited system
        let mut qlo = 1.0_f64;
        let mut qhi = 1.25_f64;
        while check_ok(&y_q_perm, &s_perm_q.scale(qhi), &v_perm_q, q_npv, q_npq) && qhi < 8.0 {
            qlo = qhi;
            qhi *= 1.25;
        }
        for _ in 0..14 {
            let mid = 0.5 * (qlo + qhi);
            if check_ok(&y_q_perm, &s_perm_q.scale(mid), &v_perm_q, q_npv, q_npq) {
                qlo = mid;
            } else {
                qhi = mid;
            }
        }
        let q_lam = (0.98 * qlo).max(1.0);
        let qp_active: Vec<usize> = (0..n_active).collect();
        let qp_pq: Vec<usize> = (0..q_npq).collect();
        let qp_theta: Vec<Option<usize>> =
            (0..n).map(|i| if i < n_active { Some(i) } else { None }).collect();
        let qp_vm: Vec<Option<usize>> =
            (0..n).map(|i| if i < q_npq { Some(i) } else { None }).collect();

        let dq_orig = run_diagnosed_nr(
            &nat.y_csc,
            &s_nat_q.scale(q_lam),
            &nat.v_init,
            &q_active,
            &q_pq,
            false,
            q_npv,
            q_npq,
            &q_theta,
            &q_vm,
            1e-8,
            40,
        );
        let dq_perm = run_diagnosed_nr(
            &y_q_perm,
            &s_perm_q.scale(q_lam),
            &v_perm_q,
            &qp_active,
            &qp_pq,
            true,
            q_npv,
            q_npq,
            &qp_theta,
            &qp_vm,
            1e-8,
            40,
        );
        let vq_diff = (0..n)
            .map(|p| (dq_perm.v[p] - dq_orig.v[from_q[p]]).norm())
            .fold(0.0_f64, f64::max);

        println!(
            "--- {name} | Q-Limited ({m_clamp} PV->PQ) + Stressed (lambda={q_lam:.4}, lambda_max~{qlo:.4}) ---"
        );
        println!(
            "  Unpermuted : conv={} iters={:2} min|V|={:.4} mis={:.2e} max_bwd={:.2e} | KLU L+U={} (nzoff={}, nblk={}, fb={})",
            dq_orig.converged,
            dq_orig.iters,
            dq_orig.min_vm,
            dq_orig.final_mis,
            dq_orig.max_bwd_err,
            dq_orig.lnz + dq_orig.unz,
            dq_orig.nzoff,
            dq_orig.nblocks,
            dq_orig.refactor_fallbacks
        );
        println!(
            "  Permuted V2: conv={} iters={:2} min|V|={:.4} mis={:.2e} max_bwd={:.2e} | KLU L+U={} (nzoff={}, nblk={}, fb={})",
            dq_perm.converged,
            dq_perm.iters,
            dq_perm.min_vm,
            dq_perm.final_mis,
            dq_perm.max_bwd_err,
            dq_perm.lnz + dq_perm.unz,
            dq_perm.nzoff,
            dq_perm.nblocks,
            dq_perm.refactor_fallbacks
        );
        println!("  Max |V_perm - P*V_orig| = {:.3e}\n", vq_diff);
    }
}
