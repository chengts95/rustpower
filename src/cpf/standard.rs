//! Default unconstrained (`k = 0`) Continuation Power Flow kernel and Bevy plugin.
//!
//! Zero QLim/RVC allocations, zero border overhead: solves classic perpendicular-intersection
//! CPF over the frozen reduced `[PQ | PV | Slack]` Jacobian `J0`.

use std::marker::PhantomData;
use std::sync::Arc;

use bevy_app::{App, Plugin};
use nalgebra::DVector;
use num_complex::Complex64;

use crate::basic::{
    jacobian_cache::JacobianCache,
    new_dsdvbus4::fill_jacobian_v4,
    newtonpf::{csc_matvec_and_scalc, fill_f_from_scalc},
    solver::{DefaultSolver, Solve},
};

use super::{
    kernel::{
        ContinuationCoords, CorrectorOutcome, CpfKernel, CpfKernelRes, CpfPointRecord,
        TangentOutput,
    },
    study::{CpfBaseline, PreparedCpfRes},
};

#[derive(Clone)]
struct StandardCheckpoint {
    v_a: Vec<f64>,
    v_m: Vec<f64>,
    loading: f64,
}

/// Unconstrained (`k = 0`) reduced-Jacobian CPF kernel.
pub struct StandardCpfKernel<S: Solve = DefaultSolver> {
    base: Arc<CpfBaseline>,
    b_dir: Vec<f64>,
    pat: JacobianCache,
    j_values: Vec<f64>,
    v: Vec<Complex64>,
    v_m: Vec<f64>,
    v_a: Vec<f64>,
    v_norm: Vec<Complex64>,
    ibus: Vec<Complex64>,
    s_calc: Vec<Complex64>,
    s_eff: Vec<Complex64>,
    fbuf: Vec<f64>,
    zbuf: Vec<f64>,
    loading: f64,
    solver: S,
    checkpoint: Option<StandardCheckpoint>,
}

impl<S: Solve + Default> StandardCpfKernel<S> {
    pub fn from_baseline(base: Arc<CpfBaseline>) -> Self {
        let mat = &base.mat;
        let n_bus = mat.v_bus_init.len();
        let n_active = mat.npq + mat.npv;
        let n_state = mat.npv + 2 * mat.npq;
        let pat = JacobianCache::build_from_permuted(
            mat.y_bus.col_offsets(),
            mat.y_bus.row_indices(),
            mat.npv,
            mat.npq,
        );
        let nnz = pat.j_row_indices.len();
        let mut b_dir = vec![0.0; n_state];
        for i in 0..n_active {
            b_dir[i] = mat.s_bus[i].re;
        }
        for i in 0..mat.npq {
            b_dir[n_active + i] = mat.s_bus[i].im;
        }
        let mut v = vec![Complex64::new(1.0, 0.0); n_bus];
        let mut v_m = vec![1.0; n_bus];
        let mut v_a = vec![0.0; n_bus];
        let mut v_norm = vec![Complex64::new(1.0, 0.0); n_bus];
        for i in 0..n_bus {
            let vi = mat.v_bus_init[i];
            v[i] = vi;
            v_m[i] = vi.norm();
            v_a[i] = vi.arg();
            v_norm[i] = Complex64::from_polar(1.0, v_a[i]);
        }
        Self {
            base,
            b_dir,
            pat,
            j_values: vec![0.0; nnz],
            v,
            v_m,
            v_a,
            v_norm,
            ibus: vec![Complex64::new(0.0, 0.0); n_bus],
            s_calc: vec![Complex64::new(0.0, 0.0); n_bus],
            s_eff: vec![Complex64::new(0.0, 0.0); n_bus],
            fbuf: vec![0.0; n_state],
            zbuf: vec![0.0; n_state],
            loading: 1.0,
            solver: S::default(),
            checkpoint: None,
        }
    }
}

impl<S: Solve> StandardCpfKernel<S> {
    fn refresh_v(&mut self) {
        for i in 0..self.v.len() {
            let unit = Complex64::from_polar(1.0, self.v_a[i]);
            self.v_norm[i] = unit;
            self.v[i] = self.v_m[i] * unit;
        }
    }

    fn eval_f(&mut self, loading: f64) -> f64 {
        let mat = &self.base.mat;
        let n_active = mat.npq + mat.npv;
        for (dst, &s) in self.s_eff.iter_mut().zip(mat.s_bus.iter()) {
            *dst = s * loading;
        }
        csc_matvec_and_scalc(
            mat.y_bus.col_offsets(),
            mat.y_bus.row_indices(),
            mat.y_bus.values(),
            &self.v,
            &mut self.ibus,
            &mut self.s_calc,
        );
        fill_f_from_scalc::<false>(&self.s_calc, &self.s_eff, mat.npq, n_active, &mut self.fbuf)
    }

    fn factor_and_solve(&mut self, rhs_is_z: bool) -> Result<(), &'static str> {
        let mat = &self.base.mat;
        let n_state = mat.npv + 2 * mat.npq;
        fill_jacobian_v4::<false>(
            &mat.y_bus,
            &self.v,
            &self.v_norm,
            &self.s_calc,
            &self.pat.j_col_ptrs,
            &self.pat.pq_ends,
            &self.pat.active_ends,
            &self.pat.diag_ptrs,
            mat.npv,
            mat.npq,
            &mut self.j_values,
        );
        let ap_ptr = self.pat.j_col_ptrs.as_ptr() as *mut usize;
        let ai_ptr = self.pat.j_row_indices.as_ptr() as *mut usize;
        let ap = unsafe { std::slice::from_raw_parts_mut(ap_ptr, self.pat.j_col_ptrs.len()) };
        let ai = unsafe { std::slice::from_raw_parts_mut(ai_ptr, self.pat.j_row_indices.len()) };
        if rhs_is_z {
            self.zbuf.copy_from_slice(&self.b_dir);
            self.solver
                .solve(ap, ai, &mut self.j_values, &mut self.zbuf, n_state)
        } else {
            for x in &mut self.fbuf {
                *x = -*x;
            }
            self.solver
                .solve(ap, ai, &mut self.j_values, &mut self.fbuf, n_state)
        }
    }

    fn sigma_min_j0(&mut self) -> f64 {
        let n_state = self.base.mat.npv + 2 * self.base.mat.npq;
        if n_state <= 800 {
            let mut j0 = nalgebra::DMatrix::<f64>::zeros(n_state, n_state);
            let cp = &self.pat.j_col_ptrs;
            let ri = &self.pat.j_row_indices;
            for col in 0..n_state {
                for p in cp[col]..cp[col + 1] {
                    j0[(ri[p], col)] = self.j_values[p];
                }
            }
            return j0.svd(false, false).singular_values.min();
        }
        let mut vec = vec![1.0 / (n_state as f64).sqrt(); n_state];
        let mut est = f64::NAN;
        for _ in 0..10 {
            if self.solver.resolve(&mut vec).is_err() {
                return 0.0;
            }
            let norm = vec.iter().map(|x| x * x).sum::<f64>().sqrt();
            if !norm.is_finite() || norm <= 0.0 {
                return 0.0;
            }
            est = 1.0 / norm;
            for x in &mut vec {
                *x /= norm;
            }
        }
        est
    }
}

impl<S: Solve + Send + Sync> CpfKernel for StandardCpfKernel<S> {
    fn solve_base_point(
        &mut self,
        base_lambda: f64,
        tol: f64,
        max_iter: usize,
        factorizations: &mut usize,
        _resolves: &mut usize,
    ) -> Result<usize, String> {
        let npq = self.base.mat.npq;
        let n_active = npq + self.base.mat.npv;
        let n_bus = self.base.mat.v_bus_init.len();
        for i in 0..n_bus {
            let vi = self.base.mat.v_bus_init[i];
            self.v[i] = vi;
            self.v_m[i] = vi.norm();
            self.v_a[i] = vi.arg();
            self.v_norm[i] = Complex64::from_polar(1.0, self.v_a[i]);
        }
        self.loading = base_lambda;

        for iter in 0..max_iter {
            let f_inf = self.eval_f(self.loading);
            if !f_inf.is_finite() {
                return Err(format!(
                    "CPF base solve at lambda={base_lambda} produced non-finite mismatch"
                ));
            }
            if f_inf < tol {
                return Ok(iter);
            }
            self.factor_and_solve(false)
                .map_err(|e| format!("CPF base solve failed at iter {iter}: {e}"))?;
            *factorizations += 1;

            let mut step = 1.0_f64;
            for i in 0..npq {
                let dvm = self.fbuf[n_active + i];
                if self.v_m[i] + step * dvm < 0.1 {
                    let allowed = (0.1 - self.v_m[i]) / dvm;
                    if allowed > 0.0 {
                        step = step.min(0.5 * allowed);
                    }
                }
            }
            for i in 0..n_active {
                self.v_a[i] += step * self.fbuf[i];
            }
            for i in 0..npq {
                self.v_m[i] += step * self.fbuf[n_active + i];
            }
            self.refresh_v();
        }
        Err(format!(
            "CPF base point lambda={base_lambda} did not converge in {max_iter} iterations"
        ))
    }

    fn save_checkpoint(&mut self) {
        self.checkpoint = Some(StandardCheckpoint {
            v_a: self.v_a.clone(),
            v_m: self.v_m.clone(),
            loading: self.loading,
        });
    }

    fn rollback_checkpoint(&mut self) {
        if let Some(cp) = self.checkpoint.clone() {
            self.v_a.copy_from_slice(&cp.v_a);
            self.v_m.copy_from_slice(&cp.v_m);
            self.loading = cp.loading;
            self.refresh_v();
        }
    }

    fn commit_accepted_point(&mut self) {}

    fn coords(&self) -> ContinuationCoords {
        let n_active = self.base.mat.npq + self.base.mat.npv;
        ContinuationCoords {
            va: self.v_a[..n_active].to_vec(),
            vm: self.v_m[..n_active].to_vec(),
            aux: Vec::new(),
            lambda: self.loading,
        }
    }

    fn apply_prediction(&mut self, tangent: &ContinuationCoords, step: f64) -> ContinuationCoords {
        let npq = self.base.mat.npq;
        let n_active = npq + self.base.mat.npv;
        for i in 0..n_active {
            self.v_a[i] += step * tangent.va[i];
        }
        for i in 0..npq {
            self.v_m[i] = (self.v_m[i] + step * tangent.vm[i]).max(0.15);
        }
        self.loading += step * tangent.lambda;
        self.refresh_v();
        self.coords()
    }

    fn compute_tangent(
        &mut self,
        prev_tangent: Option<&ContinuationCoords>,
        track_spectral: bool,
        factorizations: &mut usize,
        _resolves: &mut usize,
    ) -> Result<TangentOutput, String> {
        let npq = self.base.mat.npq;
        let n_active = npq + self.base.mat.npv;
        let _ = self.eval_f(self.loading);
        self.factor_and_solve(true)
            .map_err(|e| format!("CPF tangent J0 factorization failed: {e}"))?;
        *factorizations += 1;
        let sigma_min_j0 = if track_spectral {
            Some(self.sigma_min_j0())
        } else {
            None
        };

        let mut t_va = self.zbuf[..n_active].to_vec();
        let mut t_vm = vec![0.0; n_active];
        t_vm[..npq].copy_from_slice(&self.zbuf[n_active..n_active + npq]);
        let mut t = ContinuationCoords {
            va: std::mem::take(&mut t_va),
            vm: t_vm,
            aux: Vec::new(),
            lambda: 1.0,
        };
        let norm = t.norm();
        if !norm.is_finite() || norm < 1e-14 {
            return Err("CPF tangent norm collapsed".into());
        }
        t.scale(1.0 / norm);
        if let Some(prev) = prev_tangent {
            if prev.dot(&t) < 0.0 {
                t.scale(-1.0);
            }
        } else if t.lambda < 0.0 {
            t.scale(-1.0);
        }
        Ok(TangentOutput {
            tangent: t,
            sigma_min_j0,
            sigma_min_s: None,
        })
    }

    fn run_corrector(
        &mut self,
        pred: &ContinuationCoords,
        tangent: &ContinuationCoords,
        tol: f64,
        max_iter: usize,
        factorizations: &mut usize,
        resolves: &mut usize,
    ) -> Result<CorrectorOutcome, ()> {
        let npq = self.base.mat.npq;
        let n_active = npq + self.base.mat.npv;

        for it in 0..max_iter {
            let f_inf = self.eval_f(self.loading);
            if !f_inf.is_finite() || self.loading < 0.0 {
                return Err(());
            }
            let cur = self.coords();
            let g_arc = cur.plane_residual(pred, tangent);
            if f_inf.max(g_arc.abs()) < tol {
                return Ok(CorrectorOutcome {
                    iterations: it,
                    newly_clamped_orig_buses: Vec::new(),
                });
            }

            self.factor_and_solve(false).map_err(|_| ())?;
            *factorizations += 1;

            self.zbuf.copy_from_slice(&self.b_dir);
            self.solver.resolve(&mut self.zbuf).map_err(|_| ())?;
            *resolves += 1;

            let mut tx_zb = 0.0;
            let mut tx_d0 = 0.0;
            for i in 0..n_active {
                tx_zb += tangent.va[i] * self.zbuf[i];
                tx_d0 += tangent.va[i] * self.fbuf[i];
            }
            for i in 0..npq {
                tx_zb += tangent.vm[i] * self.zbuf[n_active + i];
                tx_d0 += tangent.vm[i] * self.fbuf[n_active + i];
            }
            let denom = tangent.lambda + tx_zb;
            if !denom.is_finite() || denom.abs() < 1e-14 {
                return Err(());
            }
            let delta_alpha = (-g_arc - tx_d0) / denom;
            if !delta_alpha.is_finite() {
                return Err(());
            }

            let mut step = 1.0_f64;
            for i in 0..npq {
                let dvm = self.fbuf[n_active + i] + delta_alpha * self.zbuf[n_active + i];
                if self.v_m[i] + step * dvm < 0.1 {
                    let allowed = (0.1 - self.v_m[i]) / dvm;
                    if allowed > 0.0 {
                        step = step.min(0.5 * allowed);
                    }
                }
            }
            for i in 0..n_active {
                self.v_a[i] += step * (self.fbuf[i] + delta_alpha * self.zbuf[i]);
            }
            for i in 0..npq {
                self.v_m[i] +=
                    step * (self.fbuf[n_active + i] + delta_alpha * self.zbuf[n_active + i]);
            }
            self.loading += step * delta_alpha;
            self.refresh_v();
        }

        let f_inf = self.eval_f(self.loading);
        let g_arc = self.coords().plane_residual(pred, tangent);
        if f_inf.is_finite() && self.loading >= 0.0 && f_inf.max(g_arc.abs()) < tol {
            Ok(CorrectorOutcome {
                iterations: max_iter,
                newly_clamped_orig_buses: Vec::new(),
            })
        } else {
            Err(())
        }
    }

    fn extract_point(
        &self,
        corr_iters: usize,
        t_lambda: f64,
        sigma_min_j0: Option<f64>,
        sigma_min_s: Option<f64>,
    ) -> CpfPointRecord {
        let mat = &self.base.mat;
        let n_bus = mat.v_bus_init.len();
        let mut voltage = DVector::zeros(n_bus);
        for (perm, &orig) in mat.from_perm.iter().enumerate() {
            voltage[orig] = self.v[perm];
        }
        CpfPointRecord {
            lambda: self.loading,
            voltage,
            corrector_iterations: corr_iters,
            clamped_qmax: 0,
            clamped_qmin: 0,
            active_border_k: 0,
            t_lambda,
            sigma_min_j0,
            sigma_min_s,
            rvc_v_actual: Vec::new(),
            rvc_status_code: Vec::new(),
        }
    }
}

/// Optional explicit Bevy plugin that installs [`StandardCpfKernel`] into a `CpfStudy` SubApp.
pub struct StandardCpfPlugin<S: Solve + Default + Send + Sync + 'static = DefaultSolver> {
    _marker: PhantomData<S>,
}

impl<S: Solve + Default + Send + Sync + 'static> Default for StandardCpfPlugin<S> {
    fn default() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

impl<S: Solve + Default + Send + Sync + 'static> Plugin for StandardCpfPlugin<S> {
    fn build(&self, app: &mut App) {
        let baseline = app
            .world()
            .get_resource::<PreparedCpfRes>()
            .expect("StandardCpfPlugin requires PreparedCpfRes in the CPF SubApp")
            .0
            .clone();
        app.insert_resource(CpfKernelRes(Box::new(
            StandardCpfKernel::<S>::from_baseline(baseline),
        )));
    }
}
