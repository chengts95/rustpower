//! TPWRS R2. Run sequentially with static KLU (or with klu_dyn).
//! cargo test --release --lib --features klu bench_tpwrs_r2 -- --ignored --nocapture --test-threads=1
//! ECS case preparation and event selection are outside all solver timings.

use bevy_ecs::prelude::{Without, World};
use nalgebra::DVector;
use nalgebra_sparse::{CooMatrix, CscMatrix, CsrMatrix};
use num_complex::Complex64;
use std::collections::{HashMap, VecDeque};
use std::hint::black_box;
use std::mem::size_of_val;
use std::time::{Duration, Instant};

use crate::basic::dsbus_dv::{dSbus_dV, dSbus_dV_old};
use crate::basic::ecs::elements::{
    BusMatrixIndex, FromBusMatrixIndex, LineID, LineParams, OutOfService, PFCommonData, PPNetwork,
    Port4MatPatch, ToBusMatrixIndex, TransformerDevice, VNominal,
    line::line_systems::closed_line_patch,
};
use crate::basic::ecs::network::{DataOps, PowerFlow, PowerGrid};
use crate::basic::ecs::powerflow::systems::PowerFlowMat;
use crate::basic::jacobian_cache::JacobianCache as V4JacobianCache;
use crate::basic::new_dsdvbus4::fill_jacobian_v4;
use crate::basic::newtonpf::{
    JacobianCache as V1Cache, build_jacobian, build_jacobian_cached, csc_matvec_and_scalc,
    newton_pf_old, newton_pf_v0,
};
use crate::basic::solver::{KLUSolver, Solve};
use crate::basic::sparse::utils::permute_csr_to_csc_sort_free;
use crate::io::pandapower::Network;

type Ybus = CscMatrix<Complex64>;
type Voltage = DVector<Complex64>;
const TOL: f64 = 1e-6;
const MAX_ITER: usize = 30;
const BATCHES: usize = 10;
const REPS: usize = 30;

struct Case {
    name: &'static str,
    mat: PowerFlowMat,
    lines: Vec<PhysicalLine>,
    iterations: usize,
}

fn load_cases() -> impl Iterator<Item = Case> {
    [
        ("IEEE 39", None, 4),
        ("IEEE 118", Some("cases/IEEE118/data.zip"), 4),
        ("PEGASE 9241", Some("cases/pegase9241/data.zip"), 6),
    ]
    .into_iter()
    .map(|(name, path, iterations)| {
        let net: Network = match path {
            None => serde_json::from_str(crate::testcases::case_ieee39::IEEE_39).unwrap(),
            Some(path) => crate::io::pandapower::load_csv_zip(&format!(
                "{}/{path}",
                env!("CARGO_MANIFEST_DIR")
            ))
            .unwrap_or_else(|e| panic!("required {name} case unavailable: {e:?}")),
        };
        let mut pf = PowerGrid::default();
        pf.world_mut().insert_resource(PPNetwork(net));
        pf.init_pf_net();
        let mat = pf.world().resource::<PowerFlowMat>().clone();
        let lines = physical_lines(pf.world_mut(), &mat);
        Case {
            name,
            mat,
            lines,
            iterations,
        }
    })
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

    NaturalSystem {
        y_csr,
        y_csc,
        s_bus,
        v_init,
        pq_buses,
        pv_buses,
        slack_buses,
        active_buses,
    }
}

fn convert(y: &CsrMatrix<Complex64>, from: &[usize], to: &[usize]) -> Ybus {
    permute_csr_to_csc_sort_free(
        y.ncols(),
        y.row_offsets(),
        y.col_indices(),
        y.values(),
        from,
        to,
    )
}

fn exact<T>(len: usize) -> Vec<T> {
    let mut v = Vec::new();
    v.reserve_exact(len);
    v
}

// Natural-order Indirect V2. Each packed record contains a source and its
// destinations. The two row classes can be interleaved in the input CSC.
struct Column<const D: usize> {
    bus: usize,
    both: std::ops::Range<usize>,
    p_only: std::ops::Range<usize>,
    diag: [usize; D],
}

struct CachedMapJacobian {
    j_col_ptrs: Vec<usize>,
    j_row_indices: Vec<usize>,
    pq: Vec<Column<4>>,
    pv: Vec<Column<1>>,
    pq_both: Vec<[usize; 5]>,
    pq_p: Vec<[usize; 3]>,
    pv_both: Vec<[usize; 3]>,
    pv_p: Vec<[usize; 2]>,
}

impl CachedMapJacobian {
    fn build(y: &Ybus, active: &[usize], pq: &[usize]) -> Self {
        let a = active.len();
        let q = pq.len();
        let mut theta = vec![None; y.ncols()];
        let mut vm = vec![None; y.ncols()];
        for (idx, &b) in active.iter().enumerate() {
            theta[b] = Some(idx);
        }
        for (idx, &b) in pq.iter().enumerate() {
            vm[b] = Some(a + idx);
        }
        let range = |k: usize| y.col_offsets()[k]..y.col_offsets()[k + 1];
        let rows = y.row_indices();
        let mut counts = [[0usize; 2]; 2];
        let mut cp = exact(a + q + 1);
        cp.push(0);
        for &k in active {
            let count = &mut counts[usize::from(vm[k].is_some())];
            let mut len = 0;
            for &i in &rows[range(k)] {
                if theta[i].is_some() {
                    let both = usize::from(vm[i].is_some());
                    count[both] += 1;
                    len += 1 + both;
                }
            }
            cp.push(cp.last().unwrap() + len);
        }
        for &k in pq {
            let c = theta[k].unwrap();
            cp.push(cp.last().unwrap() + (cp[c + 1] - cp[c]));
        }
        let nnz = cp[a + q];
        let mut ri = exact(nnz);
        for &k in active.iter().chain(pq) {
            ri.extend(rows[range(k)].iter().filter_map(|&i| theta[i]));
            ri.extend(rows[range(k)].iter().filter_map(|&i| vm[i]));
        }
        assert_eq!(ri.len(), nnz);
        let [[vp, vb], [qp, qb]] = counts;
        let mut map = Self {
            j_col_ptrs: cp,
            j_row_indices: ri,
            pq: exact(q),
            pv: exact(a - q),
            pq_both: exact(qb),
            pq_p: exact(qp),
            pv_both: exact(vb),
            pv_p: exact(vp),
        };
        // Cursor pairs advance in sorted P and Q segments. The corresponding
        // magnitude column has exactly the same relative offsets.
        for (c, &k) in active.iter().enumerate() {
            let start = map.j_col_ptrs[c];
            let end = map.j_col_ptrs[c + 1];
            let mut p = start;
            let mut r = start + map.j_row_indices[start..end].partition_point(|&row| row < a);
            let mag = vm[k].map(|m| map.j_col_ptrs[m] - start);
            let (b0, p0) = if mag.is_some() {
                (map.pq_both.len(), map.pq_p.len())
            } else {
                (map.pv_both.len(), map.pv_p.len())
            };
            let mut diag = None;
            for src in range(k) {
                let i = rows[src];
                if theta[i].is_none() {
                    continue;
                }
                let j11 = p;
                let j21 = r;
                if let Some(delta) = mag {
                    let j12 = p + delta;
                    if vm[i].is_some() {
                        let j22 = r + delta;
                        map.pq_both.push([src, j11, j21, j12, j22]);
                        if i == k {
                            diag = Some([j11, j21, j12, j22]);
                        }
                    } else {
                        map.pq_p.push([src, j11, j12]);
                    }
                } else if vm[i].is_some() {
                    map.pv_both.push([src, j11, j21]);
                } else {
                    map.pv_p.push([src, j11]);
                    if i == k {
                        diag = Some([j11, 0, 0, 0]);
                    }
                }
                p += 1;
                r += usize::from(vm[i].is_some());
            }
            let diag = diag.expect("missing Y diagonal");
            if mag.is_some() {
                map.pq.push(Column {
                    bus: k,
                    both: b0..map.pq_both.len(),
                    p_only: p0..map.pq_p.len(),
                    diag,
                });
            } else {
                map.pv.push(Column {
                    bus: k,
                    both: b0..map.pv_both.len(),
                    p_only: p0..map.pv_p.len(),
                    diag: [diag[0]],
                });
            }
        }
        map
    }

    fn metadata_bytes(&self) -> usize {
        size_of_val(&self.pq[..])
            + size_of_val(&self.pv[..])
            + size_of_val(&self.pq_both[..])
            + size_of_val(&self.pq_p[..])
            + size_of_val(&self.pv_both[..])
            + size_of_val(&self.pv_p[..])
    }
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
        for col in &self.pq {
            let k = col.bus;
            let ek = v[k].re;
            let fk = v[k].im;
            let enk = v_norm[k].re;
            let fnk = v_norm[k].im;
            let pk = scalc[k].re;
            let qk = scalc[k].im;
            let inv_vmag = 1.0 / (ek * enk + fk * fnk);

            for &[y_ptr, j11, j21, j12, j22] in &self.pq_both[col.both.clone()] {
                let i = y_row_indices[y_ptr];
                let y_ik = y_vals[y_ptr];
                let va_re = y_ik.re * ek - y_ik.im * fk;
                let va_im = y_ik.re * fk + y_ik.im * ek;
                let ei = v[i].re;
                let fi = v[i].im;
                let vm_re = y_ik.re * enk - y_ik.im * fnk;
                let vm_im = y_ik.re * fnk + y_ik.im * enk;

                j_values[j11] = fi * va_re - ei * va_im;
                j_values[j21] = -(ei * va_re + fi * va_im);
                j_values[j12] = ei * vm_re + fi * vm_im;
                j_values[j22] = fi * vm_re - ei * vm_im;
            }

            for &[y_ptr, j11, j12] in &self.pq_p[col.p_only.clone()] {
                let i = y_row_indices[y_ptr];
                let y_ik = y_vals[y_ptr];
                let va_re = y_ik.re * ek - y_ik.im * fk;
                let va_im = y_ik.re * fk + y_ik.im * ek;
                let ei = v[i].re;
                let fi = v[i].im;
                let vm_re = y_ik.re * enk - y_ik.im * fnk;
                let vm_im = y_ik.re * fnk + y_ik.im * enk;

                j_values[j11] = fi * va_re - ei * va_im;
                j_values[j12] = ei * vm_re + fi * vm_im;
            }

            unsafe {
                *j_values.get_unchecked_mut(col.diag[0]) += -qk;
                *j_values.get_unchecked_mut(col.diag[1]) += pk;
                *j_values.get_unchecked_mut(col.diag[2]) += pk * inv_vmag;
                *j_values.get_unchecked_mut(col.diag[3]) += qk * inv_vmag;
            }
        }

        // PV columns
        for col in &self.pv {
            let k = col.bus;
            let ek = v[k].re;
            let fk = v[k].im;
            let qk = scalc[k].im;

            for &[y_ptr, j11, j21] in &self.pv_both[col.both.clone()] {
                let i = y_row_indices[y_ptr];
                let y_ik = y_vals[y_ptr];
                let va_re = y_ik.re * ek - y_ik.im * fk;
                let va_im = y_ik.re * fk + y_ik.im * ek;
                let ei = v[i].re;
                let fi = v[i].im;

                j_values[j11] = fi * va_re - ei * va_im;
                j_values[j21] = -(ei * va_re + fi * va_im);
            }

            for &[y_ptr, j11] in &self.pv_p[col.p_only.clone()] {
                let i = y_row_indices[y_ptr];
                let y_ik = y_vals[y_ptr];
                let va_re = y_ik.re * ek - y_ik.im * fk;
                let va_im = y_ik.re * fk + y_ik.im * ek;
                let ei = v[i].re;
                let fi = v[i].im;

                j_values[j11] = fi * va_re - ei * va_im;
            }

            unsafe {
                *j_values.get_unchecked_mut(col.diag[0]) += -qk;
            }
        }
    }
}

// Both mapped kernels read the same PQ-first Ybus. The destination array
// follows the original PQ-first J sweep, even if the output CSC is natural.
struct PermutedDestMapJacobian {
    pattern: V4JacobianCache,
    dest: Vec<usize>,
}

impl PermutedDestMapJacobian {
    fn build(mut pattern: V4JacobianCache, output: Order) -> Self {
        let nnz = pattern.j_row_indices.len();
        let Some((active, pq)) = output.natural else {
            return Self {
                pattern,
                dest: (0..nnz).collect(),
            };
        };

        // Each output variable identifies a bus in the permuted input.
        // Invert that permutation on the reduced state (no slack, no PV Vm).
        let n = output.a + output.q;
        let mut rank = vec![usize::MAX; n];
        let columns = active
            .iter()
            .copied()
            .chain(pq.iter().map(|&k| output.a + k));
        for (new, old) in columns.clone().enumerate() {
            assert_eq!(rank[old], usize::MAX);
            rank[old] = new;
        }

        // Emit sorted natural CSC columns. Carry the old slot through each
        // row reorder so dest[old_slot] is the final, absolute write address.
        let mut cp = exact(n + 1);
        let mut rows = exact(nnz);
        let mut dest = vec![0; nnz];
        let mut column = Vec::new();
        cp.push(0);
        for old in columns {
            column.clear();
            let range = pattern.j_col_ptrs[old]..pattern.j_col_ptrs[old + 1];
            column.extend(range.map(|t| (rank[pattern.j_row_indices[t]], t)));
            column.sort_unstable_by_key(|&(row, _)| row);
            for &(row, t) in &column {
                dest[t] = rows.len();
                rows.push(row);
            }
            cp.push(rows.len());
        }
        assert_eq!(rows.len(), nnz);
        pattern.j_col_ptrs = cp;
        pattern.j_row_indices = rows;
        Self { pattern, dest }
    }

    // Keep both column loops, the prefix cuts, arithmetic and source indexing
    // in sync with fill_jacobian_v4::<false>. As in V4 each slice is indexed
    // by offset, with unchecked diagonal access. Its element is now the final
    // write address. The builder guarantees all destinations are in 0..nnz,
    // the slices partition the map and the output has exactly nnz elements.
    #[inline(always)]
    fn fill(
        &self,
        y: &Ybus,
        v: &[Complex64],
        v_norm: &[Complex64],
        scalc: &[Complex64],
        j_values: &mut [f64],
    ) {
        let V4JacobianCache {
            j_col_ptrs,
            pq_ends,
            active_ends,
            diag_ptrs,
            ..
        } = &self.pattern;
        let npq = j_col_ptrs.len() - 1 - pq_ends.len();
        let npv = pq_ends.len() - npq;
        debug_assert_eq!(self.dest.len(), j_values.len());
        macro_rules! destinations {
            ($start:expr, $len:expr) => {{ unsafe { std::slice::from_raw_parts(self.dest.as_ptr().add($start), $len) } }};
        }
        let y_col_offsets = y.col_offsets();
        let y_row_indices = y.row_indices();
        let y_vals = y.values();
        let n_active = npv + npq;

        // The angle block length is invariant under reordering. In sweep
        // order, the first npq angle columns and the magnitude columns have
        // identical lengths. Stream both maps without retaining a second CSC.
        let magnitude_start = j_col_ptrs[n_active];
        let mut next_angle = 0;
        for k in 0..npq {
            let y_start = y_col_offsets[k];
            let pq_end = pq_ends[k];
            let active_end = active_ends[k];

            let ek = v[k].re;
            let fk = v[k].im;
            let enk = v_norm[k].re;
            let fnk = v_norm[k].im;

            let pk = scalc[k].re;
            let qk = scalc[k].im;

            let vmag = ek * enk + fk * fnk;
            let inv_vmag = 1.0 / vmag;
            let diag_offset = diag_ptrs[k] - y_start;
            let j_ptr = j_values.as_mut_ptr();

            let j11_col = next_angle;
            let j12_col = magnitude_start + j11_col;
            next_angle += active_end + pq_end;
            let j21_col = j11_col + active_end;
            let j22_col = j12_col + active_end;

            let out_j11 = destinations!(j11_col, active_end);
            let out_j21 = destinations!(j21_col, pq_end);
            let out_j12 = destinations!(j12_col, active_end);
            let out_j22 = destinations!(j22_col, pq_end);
            for offset in 0..pq_end {
                let y_ptr = y_start + offset;
                let i = y_row_indices[y_ptr];
                let y_ik = y_vals[y_ptr];

                let va_re = y_ik.re * ek - y_ik.im * fk;
                let va_im = y_ik.re * fk + y_ik.im * ek;

                let ei = v[i].re;
                let fi = v[i].im;

                let vm_re = y_ik.re * enk - y_ik.im * fnk;
                let vm_im = y_ik.re * fnk + y_ik.im * enk;

                unsafe {
                    *j_ptr.add(out_j11[offset]) = fi * va_re - ei * va_im;
                    *j_ptr.add(out_j21[offset]) = -(ei * va_re + fi * va_im);
                    *j_ptr.add(out_j12[offset]) = ei * vm_re + fi * vm_im;
                    *j_ptr.add(out_j22[offset]) = fi * vm_re - ei * vm_im;
                }
            }

            for offset in pq_end..active_end {
                let y_ptr = y_start + offset;
                let i = y_row_indices[y_ptr];
                let y_ik = y_vals[y_ptr];

                let va_re = y_ik.re * ek - y_ik.im * fk;
                let va_im = y_ik.re * fk + y_ik.im * ek;

                let ei = v[i].re;
                let fi = v[i].im;

                let vm_re = y_ik.re * enk - y_ik.im * fnk;
                let vm_im = y_ik.re * fnk + y_ik.im * enk;

                unsafe {
                    *j_ptr.add(out_j11[offset]) = fi * va_re - ei * va_im;
                    *j_ptr.add(out_j12[offset]) = ei * vm_re + fi * vm_im;
                }
            }

            unsafe {
                *j_ptr.add(*out_j11.get_unchecked(diag_offset)) += -qk;
                *j_ptr.add(*out_j21.get_unchecked(diag_offset)) += pk;
                *j_ptr.add(*out_j12.get_unchecked(diag_offset)) += pk * inv_vmag;
                *j_ptr.add(*out_j22.get_unchecked(diag_offset)) += qk * inv_vmag;
            }
        }

        for k in npq..n_active {
            let y_start = y_col_offsets[k];
            let pq_end = pq_ends[k];
            let active_end = active_ends[k];
            let ek = v[k].re;
            let fk = v[k].im;
            let qk = scalc[k].im;
            let diag_offset = diag_ptrs[k] - y_start;
            let j_ptr = j_values.as_mut_ptr();

            let j11_col = next_angle;
            next_angle += active_end + pq_end;
            let j21_col = j11_col + active_end;

            let out_j11 = destinations!(j11_col, active_end);
            let out_j21 = destinations!(j21_col, pq_end);
            for offset in 0..pq_end {
                let y_ptr = y_start + offset;
                let i = y_row_indices[y_ptr];
                let y_ik = y_vals[y_ptr];

                let va_re = y_ik.re * ek - y_ik.im * fk;
                let va_im = y_ik.re * fk + y_ik.im * ek;

                let ei = v[i].re;
                let fi = v[i].im;

                unsafe {
                    *j_ptr.add(out_j11[offset]) = fi * va_re - ei * va_im;
                    *j_ptr.add(out_j21[offset]) = -(ei * va_re + fi * va_im);
                }
            }

            for offset in pq_end..active_end {
                let y_ptr = y_start + offset;
                let i = y_row_indices[y_ptr];
                let y_ik = y_vals[y_ptr];

                let va_re = y_ik.re * ek - y_ik.im * fk;
                let va_im = y_ik.re * fk + y_ik.im * ek;

                let ei = v[i].re;
                let fi = v[i].im;

                unsafe {
                    *j_ptr.add(out_j11[offset]) = fi * va_re - ei * va_im;
                }
            }
            unsafe {
                *j_ptr.add(*out_j11.get_unchecked(diag_offset)) += -qk;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Order<'a> {
    a: usize,
    q: usize,
    natural: Option<(&'a [usize], &'a [usize])>,
}
impl<'a> Order<'a> {
    fn permuted(a: usize, q: usize) -> Self {
        Self {
            a,
            q,
            natural: None,
        }
    }
    fn natural(active: &'a [usize], pq: &'a [usize]) -> Self {
        Self {
            a: active.len(),
            q: pq.len(),
            natural: Some((active, pq)),
        }
    }
    fn angle(self, i: usize) -> usize {
        self.natural.map_or(i, |(active, _)| active[i])
    }
    fn magnitude(self, i: usize) -> usize {
        self.natural.map_or(i, |(_, pq)| pq[i])
    }
}

#[derive(Clone, Copy)]
enum Assembly {
    Direct,
    Mapped,
    Elementwise,
}

enum Pattern {
    Natural(CachedMapJacobian),
    Indirect(PermutedDestMapJacobian),
    Direct(V4JacobianCache),
}
impl Pattern {
    fn build(y: &Ybus, order: Order, assembly: Assembly) -> Self {
        if matches!(assembly, Assembly::Elementwise) {
            let (active, pq) = order.natural.unwrap();
            return Self::Natural(CachedMapJacobian::build(y, active, pq));
        }
        let cache = V4JacobianCache::build_from_permuted(
            y.col_offsets(),
            y.row_indices(),
            order.a - order.q,
            order.q,
        );
        if matches!(assembly, Assembly::Mapped) {
            Self::Indirect(PermutedDestMapJacobian::build(cache, order))
        } else {
            Self::Direct(cache)
        }
    }

    fn csc(&self) -> (&[usize], &[usize]) {
        match self {
            Self::Natural(p) => (&p.j_col_ptrs, &p.j_row_indices),
            Self::Indirect(PermutedDestMapJacobian { pattern: p, .. }) | Self::Direct(p) => {
                (&p.j_col_ptrs, &p.j_row_indices)
            }
        }
    }
    fn csc_mut(&mut self) -> (&mut [usize], &mut [usize]) {
        match self {
            Self::Natural(p) => (&mut p.j_col_ptrs, &mut p.j_row_indices),
            Self::Indirect(PermutedDestMapJacobian { pattern: p, .. }) | Self::Direct(p) => {
                (&mut p.j_col_ptrs, &mut p.j_row_indices)
            }
        }
    }
    fn metadata_bytes(&self) -> usize {
        let prefix = |p: &V4JacobianCache| {
            size_of_val(&p.pq_ends[..])
                + size_of_val(&p.active_ends[..])
                + size_of_val(&p.diag_ptrs[..])
        };
        match self {
            Self::Natural(p) => p.metadata_bytes(),
            Self::Indirect(p) => prefix(&p.pattern) + size_of_val(&p.dest[..]),
            Self::Direct(p) => prefix(p),
        }
    }
    #[inline]
    fn fill(&self, y: &Ybus, v: &[Complex64], unit: &[Complex64], w: &mut FillWorkspace) {
        match self {
            Self::Natural(p) => p.fill(
                y.row_indices(),
                y.values(),
                v,
                unit,
                &w.scalc,
                &mut w.j_values,
            ),
            Self::Indirect(p) => p.fill(y, v, unit, &w.scalc, &mut w.j_values),
            Self::Direct(p) => {
                let a = p.pq_ends.len();
                let q = p.j_col_ptrs.len() - 1 - a;
                fill_jacobian_v4::<false>(
                    y,
                    v,
                    unit,
                    &w.scalc,
                    &p.j_col_ptrs,
                    &p.pq_ends,
                    &p.active_ends,
                    &p.diag_ptrs,
                    a - q,
                    q,
                    &mut w.j_values,
                );
            }
        }
    }
}

// Use the same zero-copy 64-bit CSC ABI as the production wrapper. Fail
// immediately even for the historical drivers which discard Solve::solve's Result.
#[derive(Default)]
struct CheckedKlu {
    solver: KLUSolver,
    analyses: usize,
    factors: usize,
    fallbacks: usize,
}
impl Solve for CheckedKlu {
    fn solve(
        &mut self,
        cp: &mut [usize],
        ri: &mut [usize],
        values: &mut [f64],
        rhs: &mut [f64],
        n: usize,
    ) -> Result<(), &'static str> {
        const {
            assert!(size_of::<usize>() == size_of::<i64>());
        }
        assert_eq!(cp.len(), n + 1);
        assert_eq!(cp[n], ri.len());
        assert_eq!(ri.len(), values.len());
        assert_eq!(n, rhs.len());
        let ap = cp.as_mut_ptr().cast::<i64>();
        let ai = ri.as_mut_ptr().cast::<i64>();
        let ax = values.as_mut_ptr();
        let n = n as i64;
        let k = &mut self.solver.0;
        // SAFETY: all callers supply valid CSC with a fixed pattern for this
        // solver's lifetime. Slices remain live and exclusive during each call.
        unsafe {
            if k.symbolic.is_null() {
                self.analyses += 1;
                assert_eq!(k.solve_sym(ap, ai, n), 0, "KLU analyze");
                assert!(!k.symbolic.is_null());
            }
            let mut factor = k.numeric.is_null();
            if !factor {
                let status = k.refactor(ap, ai, ax, n);
                assert!(status >= 0, "KLU refactor error {status}");
                if status != 0 {
                    self.fallbacks += 1;
                    factor = true;
                }
            }
            if factor {
                self.factors += 1;
                assert_eq!(k.factor(ap, ai, ax), 0, "KLU factor");
                assert!(!k.numeric.is_null());
            }
            assert_eq!(k.solve(rhs.as_mut_ptr(), n, 1), 0, "KLU solve");
        }
        Ok(())
    }
    fn reset(&mut self) {
        self.solver.reset();
    }
}

// Exactly the three fresh buffers included in Fig. 3(a).
struct FillWorkspace {
    ibus: Vec<Complex64>,
    scalc: Vec<Complex64>,
    j_values: Vec<f64>,
}
impl FillWorkspace {
    fn new(n: usize, pattern: &Pattern) -> Self {
        Self {
            ibus: vec![Complex64::default(); n],
            scalc: vec![Complex64::default(); n],
            j_values: vec![0.; pattern.csc().1.len()],
        }
    }
    fn power(&mut self, y: &Ybus, v: &[Complex64]) {
        csc_matvec_and_scalc(
            y.col_offsets(),
            y.row_indices(),
            y.values(),
            v,
            &mut self.ibus,
            &mut self.scalc,
        );
    }
}

struct NewtonWorkspace {
    fill: FillWorkspace,
    v: Voltage,
    unit: Voltage,
    vm: Vec<f64>,
    va: Vec<f64>,
    f: Vec<f64>,
    klu: CheckedKlu,
}
impl NewtonWorkspace {
    fn new(n: usize, p: &Pattern) -> Self {
        Self {
            fill: FillWorkspace::new(n, p),
            v: Voltage::zeros(n),
            unit: Voltage::zeros(n),
            vm: vec![0.; n],
            va: vec![0.; n],
            f: vec![0.; p.csc().0.len() - 1],
            klu: CheckedKlu::default(),
        }
    }
}

#[derive(Default)]
struct Report {
    iterations: usize,
    mismatch: f64,
    fill_time: Duration,
}
struct Diagnostics {
    j0: Vec<f64>,
    rhs: Vec<f64>,
    max_bwd: f64,
}

// A single driver for all kernels. Pattern owns the mutable CSC arrays.
// Only untimed diagnostic runs copy a RHS or capture a Jacobian.
#[allow(clippy::too_many_arguments)]
fn newton<const PROFILE: bool>(
    y: &Ybus,
    s: &Voltage,
    initial: &Voltage,
    order: Order,
    p: &mut Pattern,
    w: &mut NewtonWorkspace,
    tol: f64,
    limit: usize,
    mut diag: Option<&mut Diagnostics>,
    mut observe: impl FnMut(usize, &NewtonWorkspace),
) -> Option<Report> {
    w.v.copy_from(initial);
    for (i, z) in initial.iter().enumerate() {
        w.vm[i] = z.norm();
        w.va[i] = z.arg();
        w.unit[i] = z / w.vm[i];
    }
    let mut fill_time = Duration::ZERO;
    for iterations in 0..=limit {
        w.fill.power(y, w.v.as_slice());
        let mut mismatch = 0.0_f64;
        for i in 0..order.a {
            let b = order.angle(i);
            let x = w.fill.scalc[b].re - s[b].re;
            if !x.is_finite() {
                return None;
            }
            w.f[i] = x;
            mismatch = mismatch.max(x.abs());
        }
        for i in 0..order.q {
            let b = order.magnitude(i);
            let x = w.fill.scalc[b].im - s[b].im;
            if !x.is_finite() {
                return None;
            }
            w.f[order.a + i] = x;
            mismatch = mismatch.max(x.abs());
        }
        if mismatch < tol {
            return Some(Report {
                iterations,
                mismatch,
                fill_time,
            });
        }
        if iterations == limit {
            return None;
        }
        let start = PROFILE.then(Instant::now);
        p.fill(y, w.v.as_slice(), w.unit.as_slice(), &mut w.fill);
        if let Some(t) = start {
            fill_time += t.elapsed();
        }
        observe(iterations, w);
        let j = &mut w.fill.j_values;
        if let Some(d) = diag.as_deref_mut() {
            d.rhs.copy_from_slice(&w.f);
            if iterations == 0 {
                d.j0.copy_from_slice(j);
            }
        }
        let (cp, ri) = p.csc_mut();
        w.klu.solve(cp, ri, j, &mut w.f, order.a + order.q).unwrap();
        if let Some(d) = diag.as_deref_mut() {
            let bwd = backward_error_inf(w.f.len(), cp, ri, j, &w.f, &d.rhs);
            assert!(bwd.is_finite());
            d.max_bwd = d.max_bwd.max(bwd);
        }
        for i in 0..order.a {
            w.va[order.angle(i)] -= w.f[i];
        }
        for i in 0..order.q {
            w.vm[order.magnitude(i)] -= w.f[order.a + i];
        }
        for i in 0..order.a {
            let b = order.angle(i);
            let (sin, cos) = w.va[b].sin_cos();
            w.unit[b] = Complex64::new(cos, sin);
            w.v[b] = w.unit[b] * w.vm[b];
        }
    }
    unreachable!()
}

fn solve(
    y: &Ybus,
    s: &Voltage,
    initial: &Voltage,
    order: Order,
    p: &mut Pattern,
    w: &mut NewtonWorkspace,
) -> Report {
    newton::<false>(y, s, initial, order, p, w, TOL, MAX_ITER, None, |_, _| {})
        .expect("Newton failed")
}

fn max_dv(v: &Voltage, reference: &Voltage, from: &[usize]) -> f64 {
    assert_eq!(v.len(), reference.len());
    assert_eq!(from.len(), v.len());
    from.iter()
        .enumerate()
        .map(|(i, &b)| {
            let delta = (v[i] - reference[b]).norm();
            assert!(delta.is_finite());
            delta
        })
        .fold(0., f64::max)
}

fn check_residual(y: &Ybus, s: &Voltage, v: &Voltage, order: Order, tol: f64) {
    assert!(v.iter().all(|z| z.is_finite()));
    let mis = v.component_mul(&(y * v).conjugate()) - s;
    for i in 0..order.a {
        assert!(mis[order.angle(i)].re.abs() < tol);
    }
    for i in 0..order.q {
        assert!(mis[order.magnitude(i)].im.abs() < tol);
    }
}

// Experiment 1. All measurements use 10 batch means of 30 repetitions.
// Each implementation is preheated by complete solves for two seconds.
fn warm_up(mut run: impl FnMut()) {
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(2) {
        run();
    }
}
fn batch(mut run: impl FnMut()) -> Duration {
    let t = Instant::now();
    for _ in 0..REPS {
        run();
    }
    t.elapsed()
}
fn mean_us(total: Duration) -> f64 {
    total.as_secs_f64() * 1e6 / (BATCHES * REPS) as f64
}

fn print_solve(batches: [Duration; BATCHES]) {
    let ms = batches.map(|t| t.as_secs_f64() * 1e3 / REPS as f64);
    println!(
        "  Complete Newton solve with KLU (ms) mean={:.6} batch min={:.6} max={:.6}",
        ms.iter().sum::<f64>() / BATCHES as f64,
        ms.iter().copied().fold(f64::INFINITY, f64::min),
        ms.iter().copied().fold(0., f64::max)
    );
}

struct Inputs<'a> {
    y: &'a Ybus,
    s: &'a Voltage,
    initial: &'a Voltage,
    order: Order<'a>,
    from: &'a [usize],
    to: &'a [usize],
}

fn cold(nat: &NaturalSystem, input: &Inputs, assembly: Assembly) {
    let unit = input.initial.map(|z| z / z.norm());
    let mut times = [Duration::ZERO; 4];
    for b in 0..BATCHES {
        for r in 0..REPS {
            let t0 = Instant::now();
            let y = convert(&nat.y_csr, input.from, input.to);
            let t1 = Instant::now();
            let p = Pattern::build(&y, input.order, assembly);
            let t2 = Instant::now();
            let mut w = FillWorkspace::new(y.ncols(), &p);
            let t3 = Instant::now();
            w.power(&y, input.initial.as_slice());
            p.fill(&y, input.initial.as_slice(), unit.as_slice(), &mut w);
            let t4 = Instant::now();
            black_box((&y, &p, &w));
            if b == 0 && r == 0 {
                assert_eq!(&y, input.y);
                assert!(w.j_values.iter().all(|x| x.is_finite()));
            }
            times[0] += t1 - t0;
            times[1] += t2 - t1;
            times[2] += t3 - t2;
            times[3] += t4 - t3;
            // y, p and w drop after the last timestamp.
        }
    }
    let [perm, structure, workspace, first] = times.map(mean_us);
    println!(
        "  Cold first Jacobian at v_init (us) Y_perm={perm:.4} J_struct={structure:.4} workspace={workspace:.4} initial_power_and_first_fill={first:.4} total={:.4}",
        mean_us(times.into_iter().sum())
    );
}

fn measure(label: &str, nat: &NaturalSystem, input: &Inputs, mut p: Pattern, expected: usize) {
    let Inputs {
        y,
        s,
        initial,
        order,
        ..
    } = *input;
    let (cp, ri) = p.csc();
    let bytes = p.metadata_bytes();
    println!(
        "{label} | logical persistent metadata {bytes} B ({:.6} KiB), shared CSC j_col_ptrs + j_row_indices {} B ({:.6} KiB)",
        bytes as f64 / 1024.,
        size_of_val(cp) + size_of_val(ri),
        (size_of_val(cp) + size_of_val(ri)) as f64 / 1024.
    );
    let mut w = NewtonWorkspace::new(y.ncols(), &p);
    warm_up(|| {
        assert_eq!(
            solve(y, s, initial, order, &mut p, &mut w).iterations,
            expected
        );
        black_box(&w.v);
    });
    let assembly = match &p {
        Pattern::Natural(_) => Assembly::Elementwise,
        Pattern::Indirect(_) => Assembly::Mapped,
        Pattern::Direct(_) => Assembly::Direct,
    };
    cold(nat, input, assembly);
    let mut isolated = Duration::ZERO;
    let mut power = Duration::ZERO;
    let mut combined = Duration::ZERO;
    let mut in_loop = Duration::ZERO;
    let mut complete = [Duration::ZERO; BATCHES];
    for elapsed in &mut complete {
        // Keep an uninstrumented complete-solve series separate from the
        // per-iteration profile, so inner timers cannot inflate this total.
        *elapsed = batch(|| {
            let report = solve(y, s, initial, order, &mut p, &mut w);
            black_box(&w.v);
            assert_eq!(report.iterations, expected);
        });
        for _ in 0..REPS {
            let report = newton::<true>(
                y,
                s,
                initial,
                order,
                &mut p,
                &mut w,
                TOL,
                MAX_ITER,
                None,
                |_, _| {},
            )
            .unwrap();
            assert_eq!(report.iterations, expected);
            in_loop += report.fill_time;
        }
        isolated += batch(|| {
            p.fill(y, w.v.as_slice(), w.unit.as_slice(), &mut w.fill);
            black_box(&w.fill.j_values);
        });
        power += batch(|| {
            w.fill.power(y, w.v.as_slice());
            black_box(&w.fill.scalc);
        });
        combined += batch(|| {
            w.fill.power(y, w.v.as_slice());
            p.fill(y, w.v.as_slice(), w.unit.as_slice(), &mut w.fill);
            black_box(&w.fill.j_values);
        });
        check_residual(y, s, &w.v, order, TOL);
    }
    assert_eq!(w.klu.analyses, 1);
    assert_eq!(
        w.klu.factors, 1,
        "unexpected fresh factorization during warm solves"
    );
    println!(
        "  In-loop warm Jacobian fill ({expected} actual fills/solve) {:.6} ms/solve, {:.4} us/J",
        mean_us(in_loop) / 1000.,
        mean_us(in_loop) / expected as f64
    );
    print_solve(complete);
    println!(
        "  Isolated warm kernel microbenchmark at convergence: fill={:.4} us/J, S_calc (SpMV + power)={:.4} us, S_calc + fill={:.4} us",
        mean_us(isolated),
        mean_us(power),
        mean_us(combined)
    );
}

// Retain historical V0/V1 routines and their 2-norm stopping rule as context.
// Their returned iteration index is zero based for these nontrivial solves.
fn legacy(mat: &PowerFlowMat, reference: &Voltage, identity: &[usize], expected: usize, v1: bool) {
    let label = if v1 { "V1" } else { "V0" };
    let mut k = CheckedKlu::default();
    let driver = if v1 {
        newton_pf_old::<CheckedKlu>
    } else {
        newton_pf_v0::<CheckedKlu>
    };
    let mut run = || {
        let (v, i) = driver(
            &mat.y_bus,
            &mat.s_bus,
            &mat.v_bus_init,
            mat.npv,
            mat.npq,
            Some(TOL),
            Some(MAX_ITER),
            &mut k,
        )
        .unwrap();
        assert_eq!(i + 1, expected, "{label}");
        v
    };
    let v = run();
    let order = Order::permuted(mat.npq + mat.npv, mat.npq);
    check_residual(&mat.y_bus, &mat.s_bus, &v, order, TOL);
    let dv = max_dv(&v, reference, identity);
    assert!(dv < 1e-12, "{label} delta V {dv:e}");
    warm_up(|| {
        black_box(run());
    });
    println!("{label} (legacy) iterations={expected}, max |dV|={dv:.3e}");
    print_solve(std::array::from_fn(|_| {
        batch(|| {
            black_box(run());
        })
    }));
    assert_eq!(k.analyses, 1);
    let ext = mat.y_bus.ncols() - order.a;
    for cold in [true, false] {
        let state = if cold { &mat.v_bus_init } else { &v };
        let unit = state.map(|z| z / z.norm());
        let mut cache: Option<V1Cache> = None;
        let mut time = Duration::ZERO;
        for i in 0..=BATCHES * REPS {
            if cold {
                cache = None;
            }
            let t = Instant::now();
            let (dm, da) = if v1 {
                dSbus_dV(&mat.y_bus, state, &unit)
            } else {
                dSbus_dV_old(&mat.y_bus, state, &unit)
            };
            let j = if v1 {
                build_jacobian_cached(&dm, &da, &mut cache, mat.npq, ext)
            } else {
                build_jacobian(&dm, &da, mat.npq, ext)
            };
            let dt = t.elapsed();
            black_box((&dm, &da, &j, &cache));
            if i > 0 {
                time += dt;
            }
        }
        let boundary = if cold {
            "initial (prepared CSC)"
        } else {
            "isolated converged"
        };
        println!(
            "  Legacy {boundary} derivatives + assembly {:.4} us/J",
            mean_us(time)
        );
    }
}

// Isolate destination locality. All three sweeps share the same converged
// state, power vector and output allocation. Rotate the batch order to
// mitigate clock drift and report paired ratios separately from solve times.
fn paired_fills(y: &Ybus, w: &mut NewtonWorkspace, kernels: [&Pattern; 3]) {
    let mut samples = Vec::new();
    for round in 0..(3 * BATCHES) {
        let mut us = [0.; 3];
        for offset in 0..3 {
            let i = (round + offset) % 3;
            let mut fill = || {
                kernels[i].fill(y, w.v.as_slice(), w.unit.as_slice(), &mut w.fill);
                black_box(&w.fill.j_values);
            };
            fill();
            us[i] = batch(fill).as_secs_f64() * 1e6 / REPS as f64;
        }
        samples.push(us);
    }
    let median = |f: fn(&[f64; 3]) -> f64| {
        let mut values: Vec<_> = samples.iter().map(f).collect();
        values.sort_unstable_by(f64::total_cmp);
        let n = values.len();
        (values[(n - 1) / 2] + values[n / 2]) / 2.
    };
    println!(
        "  Paired fills ({} rotating batches x {REPS}) median us/J: V2={:.4} identity={:.4} scatter={:.4}, median ratios scatter/identity={:.4} scatter/V2={:.4}",
        samples.len(),
        median(|x| x[0]),
        median(|x| x[1]),
        median(|x| x[2]),
        median(|x| x[2] / x[1]),
        median(|x| x[2] / x[0]),
    );
}

#[test]
#[ignore = "TPWRS R2 Exp 1"]
fn bench_tpwrs_r2_exp1_indirect_v2() {
    println!("Exp 1 | Indirect V2 vs V2 | 10 x 30, 2 s warmup per driver");
    for Case {
        name,
        mat,
        iterations,
        ..
    } in load_cases()
    {
        let nat = build_natural_system(&mat);
        let n = mat.y_bus.ncols();
        let id: Vec<_> = (0..n).collect();
        let order = Order::permuted(mat.npq + mat.npv, mat.npq);
        let perm = Inputs {
            y: &mat.y_bus,
            s: &mat.s_bus,
            initial: &mat.v_bus_init,
            order,
            from: &mat.from_perm,
            to: &mat.to_perm,
        };
        let natural = Inputs {
            y: &nat.y_csc,
            s: &nat.s_bus,
            initial: &nat.v_init,
            order: Order::natural(&nat.active_buses, &nat.pq_buses),
            from: &id,
            to: &id,
        };
        // Keep Y, V and S in PQ-first order. RHS gathering and Newton step
        // updates follow the same natural reduced order as the output J.
        let active: Vec<_> = nat.active_buses.iter().map(|&b| mat.to_perm[b]).collect();
        let pq: Vec<_> = nat.pq_buses.iter().map(|&b| mat.to_perm[b]).collect();
        let scatter = Inputs {
            order: Order::natural(&active, &pq),
            ..perm
        };
        let mut mapped = Pattern::build(perm.y, scatter.order, Assembly::Mapped);
        let mut direct = Pattern::build(perm.y, order, Assembly::Direct);
        let mut indirect = Pattern::build(perm.y, order, Assembly::Mapped);
        let mut general = Pattern::build(natural.y, natural.order, Assembly::Elementwise);
        assert_eq!(direct.csc(), indirect.csc());
        assert_eq!(mapped.csc(), general.csc());
        let Pattern::Indirect(m) = &mapped else {
            unreachable!()
        };
        let moved = m.dest.iter().enumerate().filter(|&(i, &d)| i != d).count();
        let nnz = m.dest.len();
        let adjacent = m.dest.windows(2).filter(|p| p[1] == p[0] + 1).count();
        let mut slots = m.dest.clone();
        slots.sort_unstable();
        assert!(slots.into_iter().eq(0..nnz));
        let mut ws = NewtonWorkspace::new(n, &mapped);
        let mut wd = NewtonWorkspace::new(n, &direct);
        let mut wi = NewtonWorkspace::new(n, &indirect);
        let mut wn = NewtonWorkspace::new(n, &general);
        let mut trace = Vec::with_capacity(iterations);
        let rd = newton::<false>(
            perm.y,
            perm.s,
            perm.initial,
            order,
            &mut direct,
            &mut wd,
            TOL,
            MAX_ITER,
            None,
            |_, state| {
                let j = &state.fill.j_values;
                assert!(j.iter().all(|x| x.is_finite()));
                trace.push(j.to_vec());
            },
        )
        .unwrap();
        assert_eq!(trace.len(), iterations);
        let mut delta = 0.0_f64;
        let ri = newton::<false>(
            perm.y,
            perm.s,
            perm.initial,
            order,
            &mut indirect,
            &mut wi,
            TOL,
            MAX_ITER,
            None,
            |i, state| {
                let j = &state.fill.j_values;
                assert_eq!(j.len(), trace[i].len());
                for (&x, &y) in j.iter().zip(&trace[i]) {
                    assert!(x.is_finite());
                    delta = delta.max((x - y).abs());
                }
            },
        )
        .unwrap();
        assert_eq!(delta, 0.0, "{name} Jacobian mismatch");
        drop(trace);
        let mut rel_j = 0.0_f64;
        let mut check = FillWorkspace::new(n, &direct);
        let rs = newton::<false>(
            scatter.y,
            scatter.s,
            scatter.initial,
            scatter.order,
            &mut mapped,
            &mut ws,
            TOL,
            MAX_ITER,
            None,
            |_, state| {
                // Natural and permuted KLU solves can round differently.
                // Refill V2 at exactly the same voltages and injections.
                check.scalc.copy_from_slice(&state.fill.scalc);
                direct.fill(
                    perm.y,
                    state.v.as_slice(),
                    state.unit.as_slice(),
                    &mut check,
                );
                rel_j = rel_j.max(relative_jacobian(
                    &general,
                    &direct,
                    &state.fill.j_values,
                    &check.j_values,
                    natural.order,
                    &mat.to_perm,
                ));
            },
        )
        .unwrap();
        assert_eq!(rel_j, 0.0, "{name} inverse scatter Jacobian mismatch");
        drop(check);
        let rn = solve(
            natural.y,
            natural.s,
            natural.initial,
            natural.order,
            &mut general,
            &mut wn,
        );
        for r in [rd, ri, rn, rs] {
            assert_eq!(r.iterations, iterations, "{name}");
        }
        for v in [&wd.v, &wi.v, &ws.v] {
            check_residual(perm.y, perm.s, v, order, TOL);
        }
        check_residual(natural.y, natural.s, &wn.v, natural.order, TOL);
        let dv = max_dv(&wd.v, &wi.v, &id);
        let dv_nat = max_dv(&wd.v, &wn.v, &mat.from_perm);
        assert!(dv < 1e-12 && dv_nat < 1e-12, "{name} {dv:e} {dv_nat:e}");
        println!(
            "\n{name} | {iterations} iterations, same-order max entrywise Delta J={delta:.2} across all fills, max |dV|={dv:.3e}, natural max |dV|={dv_nat:.3e}"
        );
        let dv_scatter = max_dv(&wd.v, &ws.v, &id);
        assert!(
            dv_scatter < 2e-11,
            "{name} inverse scatter voltage error {dv_scatter:e}"
        );
        println!(
            "  Inverse scatter moved {moved}/{nnz} slots, {adjacent} consecutive map pairs, max relative Delta J={rel_j:.3e} across all fills, max |dV|={dv_scatter:.3e}"
        );
        paired_fills(perm.y, &mut wd, [&direct, &indirect, &mapped]);
        measure("V2-ind (natural)", &nat, &natural, general, iterations);
        measure(
            "V2-ind (permuted Y -> natural J)",
            &nat,
            &scatter,
            mapped,
            iterations,
        );
        measure("V2-ind (permuted)", &nat, &perm, indirect, iterations);
        measure("V2", &nat, &perm, direct, iterations);
        for v1 in [false, true] {
            legacy(&mat, &wd.v, &id, iterations, v1);
        }
    }
}

// Experiment 2. All indices below refer to the permuted Ybus unless noted.
struct PhysicalLine {
    id: i64,
    ends: [usize; 2],
    stamp: [Complex64; 4], // ff, tt, ft, tf
}

fn physical_lines(world: &mut World, mat: &PowerFlowMat) -> Vec<PhysicalLine> {
    let common = world.resource::<PFCommonData>();
    let inv_s = 1. / common.sbase;
    let omega = common.wbase;
    let mut zbase = vec![0.; mat.y_bus.ncols()];
    for (idx, vn) in world.query::<(&BusMatrixIndex, &VNominal)>().iter(world) {
        let kv = vn.0.0;
        zbase[idx.0] = (kv * kv) * inv_s;
    }
    let mut corridors = HashMap::new();
    let key = |f: usize, t: usize| (f.min(t), f.max(t));
    let mut branches = world.query_filtered::<
        (&FromBusMatrixIndex, &ToBusMatrixIndex, &Port4MatPatch),
        Without<OutOfService>,
    >();
    for (f, t, _) in branches.iter(world) {
        *corridors.entry(key(f.0, t.0)).or_insert(0usize) += 1;
    }
    let mut lines = Vec::new();
    for (id, f, t, params, patch) in world
        .query_filtered::<(
            &LineID,
            &FromBusMatrixIndex,
            &ToBusMatrixIndex,
            &LineParams,
            &Port4MatPatch,
        ), (Without<OutOfService>, Without<TransformerDevice>)>()
        .iter(world)
    {
        if params.parallel != 1 || f.0 == t.0 || corridors[&key(f.0, t.0)] != 1 {
            continue;
        }
        let pi = closed_line_patch(params, omega);
        if pi != patch.0 {
            continue;
        } // e.g. an open terminal
        assert!(zbase[f.0] > 0.);
        let pu = pi.scale(zbase[f.0]);
        lines.push(PhysicalLine {
            id: id.0,
            ends: [mat.to_perm[f.0], mat.to_perm[t.0]],
            stamp: [pu[(0, 0)], pu[(1, 1)], pu[(0, 1)], pu[(1, 0)]],
        });
    }
    lines.sort_unstable_by_key(|line| line.id);
    lines
}

fn slot(y: &Ybus, row: usize, col: usize) -> Option<usize> {
    let start = y.col_offsets()[col];
    let offset = y.row_indices()[start..y.col_offsets()[col + 1]]
        .binary_search(&row)
        .ok()?;
    Some(start + offset)
}

fn connected_without(graph: &[Vec<usize>], [f, t]: [usize; 2]) -> bool {
    let mut visited = vec![false; graph.len()];
    let mut queue = VecDeque::from([f]);
    visited[f] = true;
    while let Some(i) = queue.pop_front() {
        for &j in &graph[i] {
            if visited[j] || (i == f && j == t) || (i == t && j == f) {
                continue;
            }
            visited[j] = true;
            queue.push_back(j);
        }
    }
    visited.into_iter().all(|v| v)
}

struct Outage<'a> {
    line: &'a PhysicalLine,
    slots: [usize; 4],
}

impl Outage<'_> {
    fn apply(&self, values: &mut [Complex64]) -> [Complex64; 4] {
        let saved = self.slots.map(|i| values[i]);
        for (i, delta) in self.slots.into_iter().zip(self.line.stamp) {
            values[i] -= delta;
        }
        saved
    }
    fn restore(&self, values: &mut [Complex64], saved: [Complex64; 4]) {
        for (i, value) in self.slots.into_iter().zip(saved) {
            values[i] = value;
        }
    }

    fn deleted_csr(&self, nat: &NaturalSystem, mat: &PowerFlowMat) -> CsrMatrix<Complex64> {
        let y = &nat.y_csr;
        let [f, t] = self.line.ends.map(|i| mat.from_perm[i]);
        let n = y.nrows();
        let mut rp = exact(n + 1);
        let mut ci = exact(y.nnz() - 2);
        let mut vals = exact(y.nnz() - 2);
        rp.push(0);
        for i in 0..n {
            for p in y.row_offsets()[i]..y.row_offsets()[i + 1] {
                let j = y.col_indices()[p];
                if (i == f && j == t) || (i == t && j == f) {
                    continue;
                }
                let mut v = y.values()[p];
                if i == j && i == f {
                    v -= self.line.stamp[0];
                }
                if i == j && i == t {
                    v -= self.line.stamp[1];
                }
                ci.push(j);
                vals.push(v);
            }
            rp.push(vals.len());
        }
        assert_eq!(vals.len(), y.nnz() - 2);
        CsrMatrix::try_from_csr_data(n, n, rp, ci, vals).unwrap()
    }
}

const PATCHES: usize = 50;
const DELETIONS: usize = 10;
const TRAJECTORIES: usize = 5;

fn select_outages(case: &Case) -> Vec<Outage<'_>> {
    let y = &case.mat.y_bus;
    let mut graph = vec![Vec::new(); y.ncols()];
    for (i, j, &v) in y.triplet_iter() {
        if i != j && v != Complex64::default() {
            graph[i].push(j);
            graph[j].push(i);
        }
    }
    let mut selected = Vec::with_capacity(PATCHES);
    let mut islanding = 0;
    let mut skipped = 0;
    for line in &case.lines {
        let [f, t] = line.ends;
        let [Some(ff), Some(tt), Some(ft), Some(tf)] =
            [slot(y, f, f), slot(y, t, t), slot(y, f, t), slot(y, t, f)]
        else {
            skipped += 1;
            continue;
        };
        // Also reject any corridor with contributions from other device types.
        if y.values()[ft] != line.stamp[2] || y.values()[tf] != line.stamp[3] {
            skipped += 1;
            continue;
        }
        if !connected_without(&graph, line.ends) {
            islanding += 1;
            continue;
        }
        selected.push(Outage {
            line,
            slots: [ff, tt, ft, tf],
        });
        if selected.len() == PATCHES {
            break;
        }
    }
    assert_eq!(selected.len(), PATCHES);
    println!(
        "{} | selected by ascending physical LineID before solving, BFS islanding rejects={islanding}, slot/stamp rejects={skipped}, IDs={:?}",
        case.name,
        selected.iter().map(|o| o.line.id).collect::<Vec<_>>()
    );
    selected
}

fn rank_pv(mat: &PowerFlowMat, scalc: &[Complex64]) -> Vec<(usize, f64)> {
    let mut ranked: Vec<_> = (mat.npq..mat.npq + mat.npv)
        .map(|i| (mat.from_perm[i], scalc[i].im))
        .collect();
    ranked.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then(a.0.cmp(&b.0)));
    ranked
}

struct Partition {
    pq: Vec<usize>,
    from: Vec<usize>,
    to: Vec<usize>,
}

fn repartition(nat: &NaturalSystem, clamps: &[(usize, f64)]) -> Partition {
    let mut pq = nat.pq_buses.clone();
    pq.extend(clamps.iter().map(|&(b, _)| b));
    pq.sort_unstable();
    let mut from = pq.clone();
    from.extend(
        nat.pv_buses
            .iter()
            .copied()
            .filter(|b| pq.binary_search(b).is_err()),
    );
    assert_eq!(from.len(), nat.active_buses.len());
    from.extend_from_slice(&nat.slack_buses);
    let mut to = vec![0; from.len()];
    for (new, &old) in from.iter().enumerate() {
        to[old] = new;
    }
    Partition { pq, from, to }
}

fn reorder(v: &Voltage, from: &[usize]) -> Voltage {
    Voltage::from_iterator(from.len(), from.iter().map(|&b| v[b]))
}

fn injections(nat: &NaturalSystem, lambda: f64, clamps: &[(usize, f64)], factor: f64) -> Voltage {
    let mut s = nat.s_bus.scale(lambda);
    for &(b, q_base) in clamps {
        s[b].im = factor * q_base;
    }
    s
}

#[derive(Default)]
struct Stages {
    setup: Duration,
    perm: Duration,
    structure: Duration,
    workspace: Duration,
    solve: Duration,
    iterations: usize,
    events: usize,
}

impl Stages {
    // t0 precedes the CSR edit or partition change. t1 precedes conversion.
    fn rebuild(
        &mut self,
        t0: Instant,
        t1: Instant,
        y: Ybus,
        s: &Voltage,
        initial: &Voltage,
        order: Order,
    ) -> Voltage {
        let t2 = Instant::now();
        let mut p = Pattern::build(&y, order, Assembly::Direct);
        let t3 = Instant::now();
        let mut w = NewtonWorkspace::new(y.ncols(), &p);
        let t4 = Instant::now();
        let report = solve(&y, s, initial, order, &mut p, &mut w);
        let t5 = Instant::now();
        assert_eq!(w.klu.analyses, 1);
        check_residual(&y, s, &w.v, order, TOL);
        self.setup += t1 - t0;
        self.perm += t2 - t1;
        self.structure += t3 - t2;
        self.workspace += t4 - t3;
        self.solve += t5 - t4;
        self.iterations += report.iterations;
        self.events += 1;
        w.v
    }
    fn print(&self, label: &str, events: usize) {
        assert_eq!(self.events, events * TRAJECTORIES);
        let ms = |d: Duration| d.as_secs_f64() * 1000. / self.events as f64;
        let total = self.setup + self.perm + self.structure + self.workspace + self.solve;
        let share = |d: Duration| 100. * d.as_secs_f64() / total.as_secs_f64();
        println!(
            "  {label} ({events} events x {TRAJECTORIES}, ms/event) setup={:.6} Y_perm={:.6} Alg. 1={:.6} workspace={:.6} KLU+NR={:.6} total={:.6} mean_iters={:.2}",
            ms(self.setup),
            ms(self.perm),
            ms(self.structure),
            ms(self.workspace),
            ms(self.solve),
            ms(total),
            self.iterations as f64 / self.events as f64
        );
        println!(
            "    symbolic share (Y_perm + Alg. 1)/total={:.6}%, Alg. 1 alone={:.6}%, including setup={:.6}%",
            share(self.perm + self.structure),
            share(self.structure),
            share(self.setup + self.perm + self.structure)
        );
    }
}

// Both symbolic counters are attached to actual build/analyze calls.
#[derive(Default)]
struct FixedPattern {
    pattern: Option<Pattern>,
    builds: usize,
}

impl FixedPattern {
    fn get(&mut self, y: &Ybus, order: Order) -> &mut Pattern {
        self.pattern.get_or_insert_with(|| {
            self.builds += 1;
            Pattern::build(y, order, Assembly::Direct)
        })
    }
}

// Amortize timer granularity separately from the actual event timings.
// Each patch has its own values buffer, so even shared buses see the base
// diagonal on every application. No matrix copies occur inside the timers.
fn patch_microbenchmark(y: &Ybus, outages: &[Outage]) {
    let mut buffers = vec![y.values().to_vec(); outages.len()];
    let mut saved = vec![[Complex64::default(); 4]; outages.len()];
    let mut times = [Duration::ZERO; 3];
    for _ in 0..BATCHES * REPS {
        let t0 = Instant::now();
        for event in outages {
            black_box(event);
        }
        let t1 = Instant::now();
        for ((event, values), backup) in outages.iter().zip(&mut buffers).zip(&mut saved) {
            *backup = event.apply(values);
        }
        black_box(&buffers);
        let t2 = Instant::now();
        for ((event, values), &backup) in outages.iter().zip(&mut buffers).zip(&saved) {
            event.restore(values, backup);
        }
        black_box(&buffers);
        let t3 = Instant::now();
        times[0] += t1 - t0;
        times[1] += t2 - t1;
        times[2] += t3 - t2;
    }
    assert!(buffers.iter().all(|v| v == y.values()));
    let [baseline, apply, restore] = times.map(|d| mean_us(d) * 1000. / outages.len() as f64);
    println!(
        "    Batched microbenchmark (raw ns/line) apply + save={apply:.2} restore={restore:.2} empty loop={baseline:.2}"
    );
}

#[test]
#[ignore = "TPWRS R2 Exp 2"]
fn bench_tpwrs_r2_exp2_dynamic_sequences() {
    println!("Exp 2 | physical N-1, structural deletions and sequential PV-to-PQ");
    for case in load_cases().filter(|c| c.name != "IEEE 39") {
        let outages = select_outages(&case);
        let mat = &case.mat;
        let nat = build_natural_system(mat);
        let order = Order::permuted(mat.npq + mat.npv, mat.npq);
        let mut y = mat.y_bus.clone();
        let mut cache = FixedPattern::default();
        let p = cache.get(&y, order);
        let mut w = NewtonWorkspace::new(y.ncols(), p);
        let base = solve(&y, &mat.s_bus, &mat.v_bus_init, order, p, &mut w);
        assert_eq!(base.iterations, case.iterations);
        let v_base = w.v.clone();
        let ranked = rank_pv(mat, &w.fill.scalc);
        let before = (cache.builds, w.klu.analyses);
        assert_eq!(before, (1, 1));
        let mut references = Vec::with_capacity(DELETIONS);
        let mut apply = Duration::ZERO;
        let mut nr = Duration::ZERO;
        let mut restore = Duration::ZERO;
        let mut baseline = Duration::ZERO;
        let mut iters = 0;
        for rep in 0..TRAJECTORIES {
            for (idx, event) in outages.iter().enumerate() {
                let empty = Instant::now();
                black_box(event);
                baseline += empty.elapsed();
                let t0 = Instant::now();
                let saved = event.apply(y.values_mut());
                let t1 = Instant::now();
                let result = newton::<false>(
                    &y,
                    &mat.s_bus,
                    &v_base,
                    order,
                    cache.get(&y, order),
                    &mut w,
                    TOL,
                    MAX_ITER,
                    None,
                    |_, _| {},
                );
                let t2 = Instant::now();
                event.restore(y.values_mut(), saved);
                let t3 = Instant::now();
                apply += t1 - t0;
                nr += t2 - t1;
                restore += t3 - t2;
                iters += result
                    .unwrap_or_else(|| panic!("nonconvergent N-1 LineID {}", event.line.id))
                    .iterations;
                if rep == 0 && idx < DELETIONS {
                    references.push(w.v.clone());
                }
                assert_eq!(event.slots.map(|i| y.values()[i]), saved);
            }
        }
        assert_eq!(y, mat.y_bus);
        let rebuilds = cache.builds - before.0;
        let analyses = w.klu.analyses - before.1;
        assert_eq!((rebuilds, analyses), (0, 0));
        let runs = (PATCHES * TRAJECTORIES) as f64;
        let ns = |d: Duration| d.as_secs_f64() * 1e9 / runs;
        println!(
            "  Fixed pattern ({PATCHES} x {TRAJECTORIES}) symbolic rebuilds={rebuilds} KLU analyses={analyses} nonconvergent=0 mean_iters={:.2}",
            iters as f64 / runs
        );
        println!(
            "    raw apply + save={:.2} ns solve={:.6} ms restore={:.2} ns total={:.6} ms empty timer baseline={:.2} ns",
            ns(apply),
            ns(nr) / 1e6,
            ns(restore),
            ns(apply + nr + restore) / 1e6,
            ns(baseline)
        );

        patch_microbenchmark(&y, &outages);
        let mut deletion = Stages::default();
        let mut switching = Stages::default();
        let steps = [1, 5, 15];
        assert!(mat.npv >= steps[2]);
        for _ in 0..TRAJECTORIES {
            for (event, reference) in outages[..DELETIONS].iter().zip(&references) {
                let start = Instant::now();
                let csr = event.deleted_csr(&nat, mat);
                let perm = Instant::now();
                let y = convert(&csr, &mat.from_perm, &mat.to_perm);
                let v = deletion.rebuild(start, perm, y, &mat.s_bus, &v_base, order);
                let dv = v
                    .iter()
                    .zip(reference)
                    .map(|(a, b)| {
                        let d = (a - b).norm();
                        assert!(d.is_finite());
                        d
                    })
                    .fold(0., f64::max);
                assert!(
                    dv < 1e-10,
                    "LineID {} retained/deleted delta V {dv:e}",
                    event.line.id
                );
            }

            // One trajectory per repetition. Only the exogenous event schedule
            // (base |Q| ranking) is preselected. Earlier clamps remain fixed.
            let mut previous = v_base.clone();
            let mut previous_to = mat.to_perm.clone();
            for m in steps {
                let start = Instant::now();
                let clamps = &ranked[..m];
                let part = repartition(&nat, clamps);
                let order = Order::permuted(nat.active_buses.len(), part.pq.len());
                let s = reorder(&injections(&nat, 1., clamps, 0.85), &part.from);
                let initial = Voltage::from_iterator(
                    previous.len(),
                    part.from.iter().map(|&b| previous[previous_to[b]]),
                );
                let perm = Instant::now();
                let y = convert(&nat.y_csr, &part.from, &part.to);
                previous = switching.rebuild(start, perm, y, &s, &initial, order);
                previous_to = part.to;
            }
        }
        deletion.print("Structural deletion (first 10 selected IDs)", DELETIONS);
        switching.print(
            "Sequential PV->PQ (1, 5, 15 cumulative, fixed 0.85 Q_base)",
            steps.len(),
        );
    }
}

// Experiment 3. Diagnostics are collected outside all timed benchmarks.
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
    assert!(
        res.iter()
            .chain(&row_abs_sum)
            .chain(dx)
            .chain(rhs)
            .all(|x| x.is_finite())
    );
    let j_inf = row_abs_sum.into_iter().fold(0.0_f64, f64::max);
    let dx_inf = dx.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    let rhs_inf = rhs.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    let err_inf = res
        .iter()
        .zip(rhs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let denom = j_inf * dx_inf + rhs_inf;
    assert!(denom.is_finite() && denom > 0.0);
    err_inf / denom
}

// Verify the entire permutation of the sparsity pattern before reading
// either numeric array. Each original column maps bijectively to a target.
fn relative_jacobian(
    orig: &Pattern,
    perm: &Pattern,
    j_orig: &[f64],
    j_perm: &[f64],
    order: Order,
    to: &[usize],
) -> f64 {
    let (cp, ri) = orig.csc();
    let (pp, pr) = perm.csc();
    let n = order.a + order.q;
    assert_eq!(cp.len(), n + 1);
    assert_eq!(pp.len(), n + 1);
    assert_eq!(cp[n], ri.len());
    assert_eq!(pp[n], pr.len());
    assert_eq!(ri.len(), pr.len());
    assert_eq!(ri.len(), j_orig.len());
    assert_eq!(pr.len(), j_perm.len());
    let state: Vec<_> = (0..order.a)
        .map(|i| to[order.angle(i)])
        .chain((0..order.q).map(|i| order.a + to[order.magnitude(i)]))
        .collect();
    let mut sorted = state.clone();
    sorted.sort_unstable();
    assert!(sorted.into_iter().eq(0..n));
    let mut mapped = exact(ri.len());
    for c in 0..n {
        let pc = state[c];
        let src = &ri[cp[c]..cp[c + 1]];
        let dst = &pr[pp[pc]..pp[pc + 1]];
        assert_eq!(src.len(), dst.len());
        assert!(src.windows(2).chain(dst.windows(2)).all(|r| r[0] < r[1]));
        for &r in src {
            let offset = dst
                .binary_search(&state[r])
                .expect("mapped Jacobian structure mismatch");
            mapped.push(pp[pc] + offset);
        }
    }
    let mut max_j_scale = 0.0_f64;
    let mut max_abs = 0.0_f64;
    for (&x, k) in j_orig.iter().zip(mapped) {
        let y = j_perm[k];
        assert!(x.is_finite() && y.is_finite());
        max_abs = max_abs.max((x - y).abs());
        max_j_scale = max_j_scale.max(x.abs());
    }
    assert!(max_j_scale > 0.);
    let relative = max_abs / max_j_scale;
    assert!(relative.is_finite());
    relative
}

const STRESS_TOL: f64 = 1e-8;
const STRESS_LIMIT: usize = 20;

fn stress_bracket(mut converges: impl FnMut(f64) -> bool) -> (f64, f64) {
    let mut lo = 1.;
    let mut hi = 1.25;
    assert!(converges(lo), "base endpoint failed");
    while converges(hi) {
        assert!(hi < 8., "no failing upper endpoint");
        lo = hi;
        hi = (hi * 1.25).min(8.);
    }
    for _ in 0..16 {
        let mid = 0.5 * (lo + hi);
        if converges(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    assert!(
        converges(lo) && !converges(hi),
        "invalid flat-start convergence bracket"
    );
    (lo, hi)
}

fn diagnosed(label: &str, input: &Inputs, p: &mut Pattern) -> (Voltage, usize, Vec<f64>) {
    let mut w = NewtonWorkspace::new(input.y.ncols(), p);
    let mut d = Diagnostics {
        j0: vec![0.; w.fill.j_values.len()],
        rhs: vec![0.; w.f.len()],
        max_bwd: 0.,
    };
    let r = newton::<false>(
        input.y,
        input.s,
        input.initial,
        input.order,
        p,
        &mut w,
        STRESS_TOL,
        STRESS_LIMIT,
        Some(&mut d),
        |_, _| {},
    )
    .unwrap_or_else(|| panic!("{label} failed to converge"));
    check_residual(input.y, input.s, &w.v, input.order, STRESS_TOL);
    assert!(r.iterations > 0 && r.mismatch < STRESS_TOL && d.max_bwd.is_finite());
    let min_vm = w.v.iter().map(|z| z.norm()).fold(f64::INFINITY, f64::min);
    // The checked factor call established a live numeric handle owned by w.
    let k = &w.klu.solver.0;
    let numeric = unsafe { k.numeric.as_ref() }.expect("missing KLU factors");
    println!(
        "  {label} converged iters={} min|V|={min_vm:.5} mis={:.3e} max backward error={:.3e} stored lnz+unz={} nzoff={} nblocks={} fb={}",
        r.iterations,
        r.mismatch,
        d.max_bwd,
        numeric.lnz + numeric.unz,
        numeric.nzoff,
        numeric.nblocks,
        w.klu.fallbacks
    );
    (w.v, r.iterations, d.j0)
}

#[test]
#[ignore = "TPWRS R2 Exp 3"]
fn bench_tpwrs_r2_exp3_stressed_accuracy() {
    println!(
        "Exp 3 | empirical flat-start convergence limit, scaled specified net injections, tol={STRESS_TOL:e}, cap={STRESS_LIMIT}, 0.3 < |V| < 2.0"
    );
    for Case { name, mat, .. } in load_cases() {
        let nat = build_natural_system(&mat);
        let n = mat.y_bus.ncols();
        let order = Order::permuted(mat.npq + mat.npv, mat.npq);
        let mut base_pattern = Pattern::build(&mat.y_bus, order, Assembly::Direct);
        let mut base = NewtonWorkspace::new(n, &base_pattern);
        newton::<false>(
            &mat.y_bus,
            &mat.s_bus,
            &mat.v_bus_init,
            order,
            &mut base_pattern,
            &mut base,
            STRESS_TOL,
            MAX_ITER,
            None,
            |_, _| {},
        )
        .expect("base solve");
        let ranked = rank_pv(&mat, &base.fill.scalc);
        let id: Vec<_> = (0..n).collect();
        for m in [0, (mat.npv / 5).max(1)] {
            let clamps = &ranked[..m];
            let scenario = if m == 0 {
                "high loading"
            } else {
                "Q-limited, fixed 0.75 Q_base"
            };
            let part = repartition(&nat, clamps);
            let q_active = &nat.active_buses; // switching leaves the active set unchanged
            let q_pq = &part.pq;
            let to_q = &part.to;
            let original = Order::natural(q_active, q_pq);
            let permuted = Order::permuted(q_active.len(), q_pq.len());
            let y = convert(&nat.y_csr, &part.from, to_q);
            let initial = reorder(&nat.v_init, &part.from);
            let mut p = Pattern::build(&y, permuted, Assembly::Direct);
            let mut trial = |lambda: f64| {
                let s = reorder(&injections(&nat, lambda, clamps, 0.75), &part.from);
                // Each flat-start trial has a fresh KLU pivot history.
                let mut w = NewtonWorkspace::new(n, &p);
                newton::<false>(
                    &y,
                    &s,
                    &initial,
                    permuted,
                    &mut p,
                    &mut w,
                    STRESS_TOL,
                    STRESS_LIMIT,
                    None,
                    |_, _| {},
                )
                .is_some()
                    && w.v
                        .iter()
                        .all(|z| z.is_finite() && z.norm() > 0.3 && z.norm() < 2.)
            };
            let (lo, hi) = stress_bracket(&mut trial);
            let lambda = (lo * if m == 0 { 0.985 } else { 0.98 }).max(1.);
            assert!(trial(lambda));
            println!(
                "\n{name} | {scenario} ({m} PV->PQ), lambda={lambda:.7}, empirical flat-start limit [pass={lo:.8}, fail={hi:.8}]"
            );
            let s = injections(&nat, lambda, clamps, 0.75);
            let sp = reorder(&s, &part.from);
            let nat_input = Inputs {
                y: &nat.y_csc,
                s: &s,
                initial: &nat.v_init,
                order: original,
                from: &id,
                to: &id,
            };
            let perm_input = Inputs {
                y: &y,
                s: &sp,
                initial: &initial,
                order: permuted,
                from: &part.from,
                to: to_q,
            };
            let mut orig = Pattern::build(&nat.y_csc, original, Assembly::Elementwise);
            let (v, i, j) = diagnosed("unpermuted", &nat_input, &mut orig);
            let (vp, ip, jp) = diagnosed("permuted V2", &perm_input, &mut p);
            assert_eq!(i, ip, "{name} {scenario}");
            let rel = relative_jacobian(&orig, &p, &j, &jp, original, to_q);
            let dv = max_dv(&vp, &v, &part.from);
            println!("  Rel Delta J (iteration 0)={rel:.6e} max |dV|={dv:.6e}");
            assert!(rel < 1e-12 && dv < 1e-10);
        }
    }
}
