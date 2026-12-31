//! Hierarchical event continuation and independent acceptance certificates.
mod directional;
pub(crate) mod events;
pub(crate) mod recursive;
#[cfg(test)]
mod tests;
use super::*;
use crate::{basic::solver::Solve, cpf::*};
pub use directional::*;
pub(crate) use events::install;
pub use events::*;
use nalgebra::{DMatrix, DVector};
use std::time::Instant;

/// Select how much event information to collect while tracing a curve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EventMode {
    /// Accept free switches in batches and locate only obstructing constraints.
    #[default]
    FastBounce,
    /// Screen every step and certify individual switches and smooth folds.
    ExactEvents,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventKind {
    RegularSwitch,
    LimitInducedFold,
    SaddleNode,
    ActivePowerExhausted,
    AmbiguousDirection,
    DegenerateEvent,
}
#[derive(Clone, Debug, PartialEq)]
pub enum CorrectorFailure {
    MaxIterations,
    LinearSolveFailed(String),
    ActivePowerExhausted,
    LostAngleReference,
    DeviceFailure(String),
    SubdomainFailure(String),
    NonFiniteResidual,
}
#[derive(Debug, Clone)]
pub struct EventRecord {
    pub kind: EventKind,
    pub lambda: f64,
    pub inactive_margin: Option<f64>,
    pub constraints: Vec<ConstraintEvent>,
    pub direction: Option<Direction>,
    pub residual: f64,
    pub spectral: SpectralDiagnostics,
    /// Unit outgoing tangent, in the same bus order as the reported voltages.
    pub outgoing: Option<ContinuationCoords>,
    pub accepted_index: Option<usize>,
}
#[derive(Debug, Clone)]
pub struct Audit {
    pub residual: f64,
    pub kkt: f64,
    pub arc: f64,
    pub free: bool,
}
#[derive(Default, Debug, Clone)]
pub struct EventReport {
    pub boundary: Option<EventKind>,
    pub events: Vec<EventRecord>,
    pub audits: Vec<Audit>,
    pub failure: Option<CorrectorFailure>,
    pub symbolic_builds: usize,
    /// Number of interior corrected points used to locate smooth folds.
    pub snb_iterations: usize,
}

fn failure(error: Option<String>) -> CorrectorFailure {
    use CorrectorFailure::*;
    let Some(s) = error else { return MaxIterations };
    if s.contains("ActivePowerExhausted") {
        ActivePowerExhausted
    } else if s.contains("LostAngleReference") {
        LostAngleReference
    } else if s.contains("non-finite") {
        NonFiniteResidual
    } else if s.to_lowercase().contains("subdomain") {
        SubdomainFailure(s)
    } else if s.contains("solve failed") || s.contains("Schur") || s.contains("factor") {
        LinearSolveFailed(s)
    } else {
        DeviceFailure(s)
    }
}
fn point<S: Solve + Default + Send + Sync + 'static>(
    k: &KronCpfKernel<S>,
    iters: usize,
    out: &TangentOutput,
) -> CpfPointRecord {
    k.extract_point(iters, out.tangent.lambda, out.sigma_min_j0, out.sigma_min_s)
}
pub(crate) const CERTIFICATION_TOL: f64 = 1e-10;
type Plane = ContinuationCoords;
struct Incident {
    solutions: DMatrix<f64>,
    schur: Option<DMatrix<f64>>,
}
impl<S: Solve + Default + Send + Sync + 'static> KronCpfKernel<S> {
    fn table(&self) -> &EventTable {
        self.host().world().resource::<EventTable>()
    }
    fn table_mut(&mut self) -> bevy_ecs::prelude::Mut<'_, EventTable> {
        self.host_mut().world_mut().resource_mut::<EventTable>()
    }
    fn port(&mut self, mode: CpfPortMode) {
        self.host_mut()
            .world_mut()
            .resource_mut::<CpfBorderState>()
            .mode = mode
    }
    fn correct(
        &mut self,
        pred: &Plane,
        t: &Plane,
        purpose: EvaluationPurpose,
        o: &CpfOptions,
        stats: &mut CpfStats,
    ) -> Result<(usize, Audit), CorrectorFailure> {
        self.port(CpfPortMode::Corrector {
            pred: pred.clone(),
            tangent: t.clone(),
        });
        self.set_purpose(purpose);
        let opts = HostSolveOptions {
            tol: o.tol,
            max_iter: o.max_corr_iter,
            init_with_dc: false,
            reset_voltages_before_solve: false,
            ..self.solve_opts
        };
        let r = self.host_mut().solve(&opts);
        stats.factorizations += r.factorizations;
        stats.resolves += r.resolves;
        self.port(CpfPortMode::FixedLoading);
        self.table_mut().locate = None;
        debug_assert!(
            !self.table().scalar_only
                || (self.table().events.is_empty() && self.table().local_ports.is_empty())
        );
        if self.host().state().f0.iter().any(|v| !v.is_finite())
            || self
                .host()
                .world()
                .resource::<BorderTable>()
                .ports()
                .iter()
                .any(|p| !p.phi.is_finite())
        {
            return Err(CorrectorFailure::NonFiniteResidual);
        }
        if !r.converged {
            return Err(failure(r.error));
        }
        let arc = self.coords().plane_residual(pred, t).abs();
        let audit = Audit {
            residual: r.max_mismatch,
            arc,
            kkt: self.table().kkt,
            free: purpose == EvaluationPurpose::FreeCorrector,
        };
        if !r.max_mismatch.is_finite()
            || !arc.is_finite()
            || self.table().events.iter().any(|e| !e.value.is_finite())
        {
            return Err(CorrectorFailure::NonFiniteResidual);
        }
        if purpose != EvaluationPurpose::LocateEvent {
            let here = self.coords();
            let delta2 =
                |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| (a - b).powi(2)).sum::<f64>();
            let correction = ((here.lambda - pred.lambda).powi(2)
                + delta2(&here.va, &pred.va)
                + delta2(&here.vm, &pred.vm)
                + delta2(&here.aux, &pred.aux))
            .sqrt();
            if correction > self.predicted_step.max(o.tol) {
                return Err(CorrectorFailure::MaxIterations);
            }
        }
        if audit.free && !(audit.kkt < o.tol && arc < o.tol) {
            return Err(CorrectorFailure::DeviceFailure(format!(
                "failed audit {audit:?}"
            )));
        }
        Ok((r.iterations, audit))
    }

    // Exact-point linearization. Factor J0 and the incident Schur complement
    // once, applying both factors to [-p,E] as one block. No damped solves.
    fn incident(
        &mut self,
        events: &[ConstraintEvent],
        sign: f64,
        stats: &mut CpfStats,
    ) -> Result<Incident, String> {
        let n = self.host().grid().n_state();
        if is_world_native_global(self.host().world()) {
            // With the last row [0,1] the native tangent solve already supplies
            // -A^-1 p. Reuse that factor for [E;0] without a second assembly.
            self.host_mut().run_update()?;
            stats.factorizations += 1;
            let dim = self.host().grid().global_mat_dim();
            let mut block = DMatrix::zeros(dim + 1, events.len() + 1);
            let state = self.host().state();
            for (i, x) in state
                .dx_0
                .iter()
                .chain(&state.dx_dyn)
                .chain(&state.dz)
                .enumerate()
            {
                block[(i, 0)] = sign * x;
            }
            for (j, e) in events.iter().enumerate() {
                for &(i, x) in &e.column {
                    block[(i, j + 1)] += x;
                }
            }
            self.host_mut()
                .world_mut()
                .resource_mut::<MatrixWorkspace<S>>()
                .resolve_block(
                    dim + 1,
                    &mut block.as_mut_slice()[dim + 1..],
                    events.len(),
                    events.len() + 1,
                )?;
            stats.resolves += events.len();
            return Ok(Incident {
                solutions: block.rows(0, dim).into_owned(),
                schur: None,
            });
        }
        let b = self.host().world().resource::<BorderTable>().clone();
        let k = b.len() - 1;
        let cols = events.len() + 1;
        let mut rhs = DMatrix::<f64>::zeros(n + k, cols);
        for &(i, x) in &b.ports()[k].u_col {
            rhs[(i, 0)] -= sign * x
        }
        let mut c = DMatrix::<f64>::zeros(k, k);
        for (i, port) in b.ports()[..k].iter().enumerate() {
            for &(j, x) in &port.c_row {
                if j == k {
                    rhs[(n + i, 0)] -= sign * x
                } else {
                    c[(i, j)] += x
                }
            }
        }
        for (j, e) in events.iter().enumerate() {
            for &(i, x) in &e.column {
                rhs[(i, j + 1)] += x
            }
        }
        if self
            .host()
            .world()
            .contains_resource::<GlobalAssemblyWorkspace>()
        {
            self.host_mut().run_update()?;
            stats.factorizations += 1;
            let map = self
                .host()
                .world()
                .resource::<GlobalAssemblyWorkspace>()
                .active_to_fixed
                .clone();
            let mut ws = self
                .host_mut()
                .world_mut()
                .resource_mut::<MatrixWorkspace<S>>();
            let dim = ws.col_ptrs.len() - 1;
            let mut full = DMatrix::zeros(dim, cols);
            let idx = |i: usize| if i < n { i } else { n + map[i - n] };
            for j in 0..cols {
                for i in 0..n + k {
                    full[(idx(i), j)] = rhs[(i, j)]
                }
            }
            ws.resolve_block(dim, full.as_mut_slice(), cols, cols)?;
            stats.resolves += cols;
            return Ok(Incident {
                solutions: DMatrix::from_fn(n + k, cols, |i, j| full[(idx(i), j)]),
                schur: None,
            });
        }
        let mut block = DMatrix::zeros(n, cols + k);
        block.columns_mut(0, cols).copy_from(&rhs.rows(0, n));
        for (j, p) in b.ports()[..k].iter().enumerate() {
            for &(i, x) in &p.u_col {
                block[(i, cols + j)] += x
            }
        }
        self.host_mut().world_mut().resource_scope(
            |w, mut ws: bevy_ecs::prelude::Mut<MatrixWorkspace<S>>| -> Result<(), String> {
                assemble_host_jacobian_pure(
                    w.resource(),
                    w.resource(),
                    w.resource(),
                    &mut ws.j_values,
                );
                ws.factor_and_solve(n, block.column_mut(0).as_mut_slice())?;
                stats.factorizations += usize::from(n != 0);
                ws.resolve_block(n, &mut block.as_mut_slice()[n..], cols + k - 1, cols + k)?;
                stats.resolves += cols + k - 1;
                Ok(())
            },
        )?;
        rhs.rows_mut(0, n).copy_from(&block.columns(0, cols));
        if k > 0 {
            let mut y = rhs.rows(n, k).into_owned();
            for (i, p) in b.ports()[..k].iter().enumerate() {
                for &(r, w) in &p.w_row {
                    for j in 0..k {
                        c[(i, j)] -= w * block[(r, cols + j)]
                    }
                    for j in 0..cols {
                        y[(i, j)] -= w * block[(r, j)]
                    }
                }
            }
            let tol = f64::EPSILON * k as f64 * c.amax();
            let lu = c.clone().lu();
            if lu.lu_internal().diagonal().iter().any(|v| v.abs() <= tol) || !lu.solve_mut(&mut y) {
                return Err("singular incident Schur matrix".into());
            }
            let x = block.columns(0, cols) - block.columns(cols, k) * &y;
            rhs.rows_mut(0, n).copy_from(&x);
            rhs.rows_mut(n, k).copy_from(&y);
        }
        Ok(Incident {
            solutions: rhs,
            schur: Some(c),
        })
    }

    // Finish location at the converged root (host.solve stops before its
    // final factorization). Retain all incident solutions for the LCP.
    fn linearize_root(
        &mut self,
        record: &mut EventRecord,
        sign: f64,
        stats: &mut CpfStats,
    ) -> Result<Incident, EventKind> {
        if record.constraints.iter().any(|e| e.singular) {
            return Err(EventKind::DegenerateEvent);
        }
        let ids: Vec<_> = record.constraints.iter().map(|e| e.id.clone()).collect();
        self.table_mut().selected = record
            .constraints
            .iter()
            .map(|e| (e.id.clone(), e.lift))
            .collect();
        self.set_purpose(EvaluationPurpose::LocateEvent);
        self.port(CpfPortMode::Tangent { prev_tangent: None });
        self.host_mut().prepare_iteration(1);
        self.host_mut().run_pre();
        if self.host().state().last_error.is_some() {
            return Err(EventKind::DegenerateEvent);
        }
        let es: Vec<_> = ids
            .iter()
            .map(|id| self.table().get(id).cloned())
            .collect::<Option<_>>()
            .ok_or(EventKind::DegenerateEvent)?;
        record.constraints = es;
        self.incident(&record.constraints, sign, stats)
            .map_err(|_| EventKind::DegenerateEvent)
    }
    fn outgoing(
        &mut self,
        record: &mut EventRecord,
        sign: f64,
        tol: f64,
        root: Incident,
        track_spectral: bool,
    ) -> Result<Plane, EventKind> {
        let sol = root.solutions;
        let es = &record.constraints;
        let n = self.host().grid().n_state();
        let k = sol.nrows() - n;
        let r = es.len();
        self.set_purpose(EvaluationPurpose::Directional);
        let v = sol.column(0);
        let x = sol.columns(1, r);
        let mut rows = DMatrix::zeros(r, n + k);
        for (i, e) in es.iter().enumerate() {
            for &(j, u) in &e.row {
                rows[(i, j)] += u
            }
        }
        let delta = &rows * v + DVector::from_iterator(r, es.iter().map(|e| e.h_lambda * sign));
        let direct = DMatrix::from_fn(r, r, |i, j| {
            if i == j {
                es[i].direct
            } else {
                es[i]
                    .coupling
                    .iter()
                    .filter(|(id, _)| *id == es[j].id)
                    .map(|(_, x)| *x)
                    .sum()
            }
        });
        let m = &rows * x + direct;
        let mut dir = solve_direction(&m, &delta, tol)?;
        let step = v * dir.loading_rate - x * &dir.eta;
        let dl = sign * dir.loading_rate;
        if step.iter().any(|v| !v.is_finite()) || !dl.is_finite() {
            return Err(EventKind::DegenerateEvent);
        }
        // Verify A dx + p dl + E eta in the original sparse rows, independently
        // of the reduced LCP residual. Scale by the absolute row products.
        let world = self.host().world();
        let ws = world.resource::<MatrixWorkspace<S>>();
        let b = world.resource::<BorderTable>();
        let mut residual = vec![0.; n + k];
        let mut scale = vec![1.; n + k];
        let mut add = |i: usize, x: f64| {
            residual[i] += x;
            scale[i] += x.abs()
        };
        let native = is_world_native_global(world);
        let physical = if native { n + k } else { n };
        for j in 0..physical + usize::from(native) {
            for l in ws.col_ptrs[j]..ws.col_ptrs[j + 1] {
                let i = ws.row_indices[l];
                if i < physical {
                    add(i, ws.j_values[l] * if j == physical { dl } else { step[j] })
                }
            }
        }
        let rate = |j: usize| if j == k { dl } else { step[n + j] };
        for (i, p) in b.ports().iter().enumerate() {
            for &(j, x) in &p.u_col {
                add(j, x * rate(i))
            }
            if i < k {
                for &(j, x) in &p.w_row {
                    add(n + i, x * step[j])
                }
                for &(j, x) in &p.c_row {
                    add(n + i, x * rate(j))
                }
            }
        }
        for (e, u) in es.iter().zip(&dir.eta) {
            for &(j, x) in &e.column {
                add(j, x * u)
            }
        }
        for (r, s) in residual.iter().zip(scale) {
            if !r.is_finite() || !s.is_finite() || r.abs() > tol * s {
                return Err(EventKind::DegenerateEvent);
            }
            dir.residual = dir.residual.max(r.abs() / s);
        }
        let mut state = self.host_mut().world_mut().resource_mut::<HostState>();
        state.dx_0.copy_from_slice(&step.as_slice()[..n]);
        if native {
            let split = n + state.dx_dyn.len();
            state.dx_dyn.copy_from_slice(&step.as_slice()[n..split]);
            state.dz.copy_from_slice(&step.as_slice()[split..]);
        } else {
            state.du = step.as_slice()[n..].to_vec();
            state.du.push(dl);
        }
        state.d_alpha = dl;
        state.schur_fallback_used = false;
        if native {
            self.host_mut()
                .world_mut()
                .resource_mut::<NativeGlobalWorkspace>()
                .last_d_alpha = dl;
        }
        self.host_mut()
            .world_mut()
            .resource_mut::<CpfBorderState>()
            .d_alpha = dl;
        recursive::set_direction(self.host_mut(), es, dir.eta.as_slice());
        let mut t = self.read_tangent_coords(Some(BorderHandle(k)));
        recursive::extend_tangent(self.host_mut(), &mut t);
        self.tangent_raw_scale = t.norm().recip();
        t.scale(self.tangent_raw_scale);
        if !self.tangent_raw_scale.is_finite() {
            return Err(EventKind::DegenerateEvent);
        }
        record.kind = if dir.ratio < 0. {
            EventKind::LimitInducedFold
        } else {
            EventKind::RegularSwitch
        };
        record.direction = Some(dir);
        record.outgoing = Some(t.clone());
        if track_spectral && record.kind == EventKind::LimitInducedFold {
            let w = self.host().world();
            record.spectral = spectral::diagnostics_with_s(
                w.resource::<MatrixWorkspace<S>>(),
                n,
                k,
                (!native).then(|| w.resource()),
                root.schur.as_ref(),
            );
        }
        Ok(t)
    }

    pub(super) fn advance(
        &mut self,
        start: &EventTable,
        track_spectral: bool,
        pred: &Plane,
        t: &Plane,
        step: f64,
        o: &CpfOptions,
        stats: &mut CpfStats,
    ) -> Result<Trial, CorrectorFailure> {
        let tol = o.tol;
        let frozen = self.correct(pred, t, EvaluationPurpose::EventScreen, o, stats);
        let crossed = |table: &EventTable| {
            start
                .events
                .iter()
                .filter_map(|a| {
                    let b = table.get(&a.id)?;
                    (b.value >= -b.tolerance(tol, tol) && b.value > a.value)
                        .then(|| (a.id.clone(), (-a.value / (b.value - a.value)).clamp(0., 1.)))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
        };
        let mut first = crossed(self.table());
        if frozen.is_err() {
            self.rollback_checkpoint();
            self.set_purpose(EvaluationPurpose::EventScreen);
            self.apply_prediction(t, step);
            self.host_mut().prepare_iteration(1);
            self.host_mut().run_pre();
            first = crossed(self.table());
        }
        let Some((mut id, mut fraction)) = first else {
            let (iters, _) = frozen?;
            let (free, audit) =
                self.correct(pred, t, EvaluationPurpose::FreeCorrector, o, stats)?;
            return Ok(Trial::Accepted {
                iters: iters + free,
                audit,
                orient: t.clone(),
                reversed: false,
                event: None,
            });
        };
        // Refine the earliest secant intersection. If any other inequality is
        // violated there, it brackets an earlier event on this same branch.
        for _ in 0..start.events.len() {
            self.rollback_checkpoint();
            self.set_purpose(EvaluationPurpose::LocateEvent);
            self.apply_prediction(t, step * fraction);
            self.table_mut().locate = Some(id.clone());
            let (_, audit) = self.correct(pred, t, EvaluationPurpose::LocateEvent, o, stats)?;
            let offset = self.coords().plane_residual(pred, t);
            if (self.coords().lambda - pred.lambda).abs() > step + tol
                || offset > tol
                || offset < -step - tol
            {
                return Err(CorrectorFailure::MaxIterations);
            }
            if self
                .table()
                .events
                .iter()
                .any(|e| e.value > e.tolerance(tol, tol))
            {
                let Some((other, f)) = crossed(self.table()) else {
                    return Err(CorrectorFailure::MaxIterations);
                };
                if other == id {
                    return Err(CorrectorFailure::MaxIterations);
                }
                id = other;
                fraction *= f;
                continue;
            }
            let mut critical: Vec<_> = self
                .table()
                .events
                .iter()
                .filter(|e| e.value.abs() <= e.tolerance(tol, tol))
                .cloned()
                .collect();
            critical.sort_by(|a, b| a.bus.cmp(&b.bus).then_with(|| a.id.cmp(&b.id)));
            if !critical.iter().any(|e| e.id == id) || audit.kkt >= tol {
                return Err(CorrectorFailure::MaxIterations);
            }
            let mut record = EventRecord {
                kind: EventKind::ActivePowerExhausted,
                inactive_margin: self
                    .table()
                    .events
                    .iter()
                    .filter(|e| !e.exhausted && e.value < -e.tolerance(tol, tol))
                    .map(|e| -e.value)
                    .min_by(f64::total_cmp),
                lambda: self.coords().lambda,
                constraints: critical,
                direction: None,
                residual: audit.residual,
                spectral: Default::default(),
                outgoing: None,
                accepted_index: None,
            };
            let nose = CpfNose {
                lambda: record.lambda,
                voltage: self.extract_point(0, 0., None, None).voltage,
            };
            if record.constraints.iter().any(|e| e.exhausted) {
                return Ok(Trial::Boundary(record));
            }
            let sign = t.lambda.signum();
            let out = self
                .linearize_root(&mut record, sign, stats)
                .and_then(|sol| self.outgoing(&mut record, sign, tol, sol, track_spectral));
            self.table_mut().selected.clear();
            let out = match out {
                Ok(x) => x,
                Err(kind) => {
                    record.kind = kind;
                    return Ok(Trial::Boundary(record));
                }
            };
            let state = self.host().state();
            let n = state.dx_0.len();
            let mut safe = step;
            for e in &self.table().events {
                if record.constraints.iter().any(|c| c.id == e.id) {
                    continue;
                }
                // Inactive rows can share eliminated state with the switching set.
                let feedback = e
                    .coupling
                    .iter()
                    .map(|(id, x)| {
                        record
                            .constraints
                            .iter()
                            .position(|c| &c.id == id)
                            .map_or(0., |j| x * record.direction.as_ref().unwrap().eta[j])
                    })
                    .sum::<f64>();
                let rate = (e.h_lambda * state.d_alpha - feedback
                    + e.row
                        .iter()
                        .map(|&(j, x)| {
                            x * if j < n {
                                state.dx_0[j]
                            } else if !state.du.is_empty() {
                                state.du[j - n]
                            } else if j - n < state.dx_dyn.len() {
                                state.dx_dyn[j - n]
                            } else {
                                state.dz[j - n - state.dx_dyn.len()]
                            }
                        })
                        .sum::<f64>())
                    * self.tangent_raw_scale;
                if rate > 0. && e.value < 0. {
                    safe = safe.min(-e.value / rate)
                }
            }
            let next = self.apply_prediction(&out, safe * o.step_shrink);
            let (iters, audit) =
                self.correct(&next, &out, EvaluationPurpose::FreeCorrector, o, stats)?;
            // The outgoing trial must realize exactly the complementary support.
            for e in &start.events {
                let active = record
                    .constraints
                    .iter()
                    .zip(record.direction.as_ref().unwrap().eta.iter())
                    .any(|(c, &eta)| c.id == e.id && eta > tol);
                if let Some(after) = self.table().get(&e.id) {
                    if (after.release != e.release) != active {
                        return Err(CorrectorFailure::MaxIterations);
                    }
                } else if active
                    || (e.release
                        && !record.constraints.iter().any(|c| {
                            c.id.path == e.id.path
                                && c.id.entity == e.id.entity
                                && c.id.channel == e.id.channel
                                && c.id.member == 0
                        }))
                {
                    return Err(CorrectorFailure::DeviceFailure(format!(
                        "missing event {:?}",
                        e.id
                    )));
                }
            }
            // A smooth maximum can put the landing below an increasing corner.
            // Defer the displacement check until the landing tangent is available.
            let reversed = (next.lambda - record.lambda)
                * (self.host().state().loading_alpha - record.lambda)
                < 0.;
            return Ok(Trial::Accepted {
                iters,
                audit,
                orient: out,
                reversed,
                event: Some((record, nose)),
            });
        }
        Err(CorrectorFailure::MaxIterations)
    }

    /// Trace the CPF and retain certificates independently of the legacy report.
    pub fn run_nonsmooth(
        &mut self,
        opts: &CpfRunOptions,
    ) -> Result<(CpfStudyReport, EventReport), String> {
        self.run_nonsmooth_with_mode(opts, EventMode::default())
    }

    pub fn run_nonsmooth_with_mode(
        &mut self,
        opts: &CpfRunOptions,
        mode: EventMode,
    ) -> Result<(CpfStudyReport, EventReport), String> {
        opts.validate()?;
        if is_world_native_global(self.host().world()) {
            let w = self.host_mut().world_mut();
            use bevy_ecs::prelude::Without;
            let mut live =
                w.query_filtered::<&SubdomainHost<S>, Without<FrozenExternalEquivalent>>();
            if live.iter(w).next().is_some() {
                return Err("NativeGlobal does not support live SubdomainHost borders. Use FlattenAll or Schur".into());
            }
        }
        recursive::begin(self.host_mut());
        if let Some(mut cfg) = self
            .host_mut()
            .world_mut()
            .get_resource_mut::<QlimControlConfig>()
        {
            cfg.allow_pv_release = true;
        }
        self.table_mut().scalar_only = mode == EventMode::FastBounce;
        let result = self.trace(opts, mode);
        recursive::end(self.host_mut());
        self.set_purpose(EvaluationPurpose::BaseSolve);
        self.port(CpfPortMode::FixedLoading);
        result
    }
    fn free_trial(
        &mut self,
        t: &Plane,
        step: f64,
        opts: &CpfRunOptions,
        faces: &mut Vec<u8>,
        stats: &mut CpfStats,
    ) -> Option<(TangentOutput, usize, Audit)> {
        std::mem::swap(faces, &mut self.table_mut().faces);
        self.set_purpose(EvaluationPurpose::FreeCorrector);
        let pred = self.apply_prediction(t, step);
        let (iters, audit) = self
            .correct(&pred, t, EvaluationPurpose::FreeCorrector, &opts.cpf, stats)
            .ok()?;
        let next = self
            .compute_tangent(
                Some(t),
                opts.track_spectral,
                &mut stats.factorizations,
                &mut stats.resolves,
            )
            .ok()?;
        // A reversal across different faces cannot certify a smooth bracket.
        // Locate the first intersection and certify its outgoing direction.
        let corner = t.lambda > 0. && next.tangent.lambda <= 0. && self.table().faces != *faces;
        (next.tangent.dot(t) > 0. && !corner).then_some((next, iters, audit))
    }

    fn screened_trial(
        &mut self,
        t: &Plane,
        step: f64,
        o: &CpfOptions,
        track: bool,
        stats: &mut CpfStats,
    ) -> Result<Trial, CorrectorFailure> {
        if self.table().scalar_only {
            // Restore the incident branch, including child recovery vectors.
            // Rebuild its guards once, before any frozen extrapolation.
            self.rollback_checkpoint();
            self.table_mut().scalar_only = false;
            self.compute_tangent(
                Some(t),
                false,
                &mut stats.factorizations,
                &mut stats.resolves,
            )
            .map_err(CorrectorFailure::LinearSolveFailed)?;
            self.save_checkpoint();
        }
        let start = self.table().clone();
        self.set_purpose(EvaluationPurpose::EventScreen);
        let pred = self.apply_prediction(t, step);
        let strict = CpfOptions {
            tol: o.tol.min(CERTIFICATION_TOL),
            ..*o
        };
        self.advance(&start, track, &pred, t, step, &strict, stats)
    }

    fn trace(
        &mut self,
        opts: &CpfRunOptions,
        mode: EventMode,
    ) -> Result<(CpfStudyReport, EventReport), String> {
        let started = Instant::now();
        let mut report = CpfStudyReport::default();
        let mut log = EventReport::default();
        let mut o = opts.cpf;
        let fast = mode == EventMode::FastBounce;
        if !fast {
            o.tol = o.tol.min(CERTIFICATION_TOL);
        }
        let stats = &mut report.stats;
        let it = self.solve_base_point(
            opts.base_lambda,
            o.tol,
            o.base_max_iter,
            &mut stats.factorizations,
            &mut stats.resolves,
        )?;
        let mut tangent = self.compute_tangent(
            None,
            opts.track_spectral,
            &mut stats.factorizations,
            &mut stats.resolves,
        )?;
        let base = Audit {
            residual: self.host().state().max_mismatch,
            arc: 0.,
            kkt: self.table().kkt,
            free: false,
        };
        if !(base.kkt < o.tol) {
            return Err(format!("base KKT failure {base:?}"));
        }
        log.audits.push(base);
        report.points.push(point(self, it, &tangent));
        let mut step = o.step0;
        let mut lower = opts.trace_lower_branch_points;
        let mut faces = Vec::new();
        while report.points.len() < o.max_points {
            let t = &tangent.tangent;
            let was_lower = report.nose.is_some();
            self.save_checkpoint();
            let attempt = if fast
                && let Some((next, iters, audit)) =
                    self.free_trial(t, step, opts, &mut faces, stats)
            {
                Ok((next, iters, audit, None))
            } else {
                let trial = self.screened_trial(t, step, &o, opts.track_spectral, stats);
                self.table_mut().scalar_only = fast;
                match trial {
                    Ok(Trial::Boundary(r)) => {
                        log.boundary = Some(r.kind);
                        if r.kind == EventKind::ActivePowerExhausted {
                            log.failure = Some(CorrectorFailure::ActivePowerExhausted)
                        }
                        log.events.push(r);
                        break;
                    }
                    Ok(Trial::Accepted {
                        iters,
                        audit,
                        orient,
                        reversed,
                        event,
                    }) => self
                        .compute_tangent(
                            Some(&orient),
                            opts.track_spectral,
                            &mut stats.factorizations,
                            &mut stats.resolves,
                        )
                        .map_err(CorrectorFailure::LinearSolveFailed)
                        .and_then(|next| {
                            let post_snb = !was_lower
                                && event
                                    .as_ref()
                                    .is_some_and(|(r, _)| r.kind == EventKind::RegularSwitch)
                                && orient.lambda > 0.
                                && next.tangent.lambda <= 0.;
                            if next.tangent.dot(&orient) > 0. && (!reversed || post_snb) {
                                Ok((
                                    next,
                                    iters,
                                    audit,
                                    event.map(|(r, z)| (r, z, orient, post_snb)),
                                ))
                            } else {
                                Err(CorrectorFailure::MaxIterations)
                            }
                        }),
                    Err(e) => Err(e),
                }
            };
            let (mut next, mut iters, mut audit, event) = match attempt {
                Ok(v) => v,
                Err(e) => {
                    self.rollback_checkpoint();
                    self.table_mut().scalar_only = fast;
                    step *= o.step_shrink;
                    if step < o.step_min {
                        log.failure = Some(e);
                        if report.nose.is_none() {
                            report.termination = CpfTermination::StepBelowMinimum
                        }
                        break;
                    }
                    continue;
                }
            };
            let mut sample = None;
            let mut corner = None;
            let smooth_snb =
                event.is_none() && !was_lower && t.lambda > 0. && next.tangent.lambda <= 0.;
            if let Some((mut r, nose, out, post_snb)) = event {
                r.accepted_index = Some(report.points.len());
                if !was_lower && r.kind == EventKind::LimitInducedFold {
                    report.nose = Some(nose);
                    report.bifurcation = BifurcationType::LimitInduced {
                        trigger_buses: r
                            .constraints
                            .iter()
                            .zip(&r.direction.as_ref().unwrap().eta)
                            .filter_map(|(c, &eta)| {
                                (eta > o.tol.min(CERTIFICATION_TOL)).then_some(c.bus)
                            })
                            .collect(),
                    };
                } else if post_snb {
                    corner = Some((nose, out));
                }
                log.events.push(r)
            }
            if smooth_snb || corner.is_some() {
                // apply_prediction recorded the actual plane distance, including any
                // reduction for inactive constraints and the post-switch shrink.
                let (t, h) = corner
                    .as_ref()
                    .map_or((t, step), |(_, out)| (out, self.predicted_step));
                report.bifurcation = BifurcationType::SaddleNode;
                if fast {
                    let right = point(self, iters, &next);
                    let prev = report.points.last().unwrap();
                    let (lambda, voltage) = corner
                        .as_ref()
                        .map_or((prev.lambda, &prev.voltage), |(z, _)| {
                            (z.lambda, &z.voltage)
                        });
                    let nose = hermite_nose(lambda, voltage, t, &right, &next.tangent, h);
                    log.events.push(saddle_record(
                        nose.lambda,
                        audit.residual,
                        self.spectral_diagnostics(),
                    ));
                    report.nose = Some(nose);
                    sample = Some(right);
                } else {
                    // Only now is it safe to replace the incident checkpoint.
                    let from_right = corner.is_some();
                    if from_right {
                        self.save_checkpoint();
                    }
                    let (critical, record) = self.refine_snb(
                        t,
                        &next.tangent,
                        from_right,
                        h,
                        &o,
                        opts.track_spectral,
                        stats,
                        &mut log.snb_iterations,
                    )?;
                    report.nose = Some(critical);
                    log.events.push(record);
                    self.rollback_checkpoint();
                    if !from_right {
                        self.set_purpose(EvaluationPurpose::FreeCorrector);
                        let pred = self.apply_prediction(t, h);
                        (iters, audit) = self
                            .correct(&pred, t, EvaluationPurpose::FreeCorrector, &o, stats)
                            .map_err(|e| format!("{e:?}"))?;
                    }
                    next = self.compute_tangent(
                        Some(t),
                        opts.track_spectral,
                        &mut stats.factorizations,
                        &mut stats.resolves,
                    )?;
                }
            }
            self.commit_accepted_point();
            report
                .points
                .push(sample.unwrap_or_else(|| point(self, iters, &next)));
            log.audits.push(audit);
            tangent = next;
            if report.nose.is_some() {
                report.termination = CpfTermination::NosePassed;
                if was_lower {
                    lower = lower.saturating_sub(1)
                }
                if lower == 0 {
                    break;
                }
            }
            if was_lower
                || report.nose.is_none()
                || report.bifurcation != BifurcationType::SaddleNode
            {
                step = (step * o.step_grow).min(o.step_max);
            }
        }
        log.symbolic_builds = self
            .host()
            .world()
            .resource::<MatrixWorkspace<S>>()
            .symbolic_builds;
        stats.elapsed = started.elapsed();
        Ok((report, log))
    }
    fn refine_snb(
        &mut self,
        t: &Plane,
        right: &Plane,
        from_right: bool,
        step: f64,
        o: &CpfOptions,
        track: bool,
        stats: &mut CpfStats,
        iterations: &mut usize,
    ) -> Result<(CpfNose, EventRecord), String> {
        let (mut lo, mut hi) = (0., step);
        let (mut a, mut b) = (t.lambda, right.lambda);
        let projection = t.dot(right);
        let mut discarded: Option<(f64, f64)> = None;
        loop {
            // Invert t_lambda(s) at zero. Start with the bracket secant,
            // then use the discarded endpoint for a second divided difference.
            // Repeated ordinates or extrapolation fall back to the secant.
            let slope = (hi - lo) / (b - a);
            let secant = lo - a * slope;
            let interior = |x: &f64| *x > lo && *x < hi;
            let mid = if b == 0. {
                hi
            } else {
                discarded
                    .filter(|&(_, c)| c != a && c != b)
                    .map(|(s, c)| secant + a * b * ((s - hi) / (c - b) - slope) / (c - a))
                    .filter(interior)
                    .or_else(|| interior(&secant).then_some(secant))
                    .unwrap_or((lo + hi) / 2.)
            };
            *iterations += 1;
            self.rollback_checkpoint();
            // The plane normal stays t. Predicting from the validated right
            // endpoint along -u by (h-s)/(t.u) targets the same plane s.
            let pred = if from_right {
                self.tangent_raw_scale *= -1.;
                self.apply_prediction(right, (step - mid) / projection)
            } else {
                self.apply_prediction(t, mid)
            };
            let (iters, audit) = self
                .correct(&pred, t, EvaluationPurpose::FreeCorrector, o, stats)
                .map_err(|e| format!("{e:?}"))?;
            let out = self.compute_tangent(
                Some(t),
                false,
                &mut stats.factorizations,
                &mut stats.resolves,
            )?;
            let f = out.tangent.lambda;
            if f.abs() <= o.tol || hi - lo <= o.tol || mid == lo || mid == hi {
                if track {
                    self.compute_tangent(
                        Some(t),
                        true,
                        &mut stats.factorizations,
                        &mut stats.resolves,
                    )?;
                }
                let pt = point(self, iters, &out);
                return Ok((
                    CpfNose {
                        lambda: pt.lambda,
                        voltage: pt.voltage,
                    },
                    saddle_record(pt.lambda, audit.residual, self.spectral_diagnostics()),
                ));
            }
            if f > 0. {
                discarded = Some((lo, a));
                (lo, a) = (mid, f);
            } else {
                discarded = Some((hi, b));
                (hi, b) = (mid, f);
            }
        }
    }
}

fn saddle_record(lambda: f64, residual: f64, spectral: SpectralDiagnostics) -> EventRecord {
    EventRecord {
        kind: EventKind::SaddleNode,
        inactive_margin: None,
        lambda,
        constraints: vec![],
        direction: None,
        residual,
        spectral,
        outgoing: None,
        accepted_index: None,
    }
}

fn hermite_nose(
    lambda: f64,
    voltage: &DVector<num_complex::Complex64>,
    t: &Plane,
    right: &CpfPointRecord,
    u: &Plane,
    step: f64,
) -> CpfNose {
    // Parameterize by the incident hyperplane distance. The derivative of
    // the cubic in Bernstein form is [a,b,c]. Solve for x/(1-x) without
    // cancellation, using opposite signs at the two ends.
    use num_complex::Complex64;
    let end = step / t.dot(u);
    let a = step * t.lambda;
    let c = end * u.lambda;
    let b = 3. * (right.lambda - lambda) - a - c;
    let root = (b * b - a * c).sqrt();
    let x = if b <= 0. {
        a / (a + root - b)
    } else {
        (root + b) / (root + b - c)
    };
    let y = 1. - x;
    let h = x * x * (3. - 2. * x);
    let dh0 = x * y * y;
    let dh1 = -x * x * y;
    let dv = |v: Complex64, t: &Plane, i: usize| {
        Complex64::from_polar(t.vm[i], v.arg()) + v * Complex64::new(0., t.va[i])
    };
    CpfNose {
        lambda: lambda + h * (right.lambda - lambda) + dh0 * a + dh1 * c,
        voltage: DVector::from_fn(voltage.len(), |i, _| {
            let (v, w) = (voltage[i], right.voltage[i]);
            v + (w - v) * h + dv(v, t, i) * (dh0 * step) + dv(w, u, i) * (dh1 * end)
        }),
    }
}
pub(super) enum Trial {
    Accepted {
        iters: usize,
        audit: Audit,
        orient: Plane,
        reversed: bool,
        event: Option<(EventRecord, CpfNose)>,
    },
    Boundary(EventRecord),
}

#[cfg(test)]
mod backend_and_devices_tests;
#[cfg(test)]
mod recursive_tests;
