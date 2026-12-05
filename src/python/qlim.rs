//! Python bindings for Augmented Power Flow and Continuation Power Flow
//! (`crate::kron_ecs`: `Global` sparse augmented matrix & `Schur` wavefront complement).
//!
//! Mirrors `src/python/lmpf.rs` and `src/python/n1.rs`: owns a private
//! [`AugmentedStudy`] tied to its source [`PowerGrid`] and never mutates
//! the source grid unless [`Study::apply`] is called explicitly.

use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyDict,
};

use crate::basic::ecs::elements::PFCommonData;
use crate::basic::ecs::network::DataOps;
use crate::cpf::CpfOptions;
use crate::kron_ecs::{AugmentedBackend, AugmentedInit, AugmentedStudy, prepare_augmented_with};
use crate::qlim::{
    BifurcationType, BusQStatus, CpfQlimOptions, CpfQlimReport as NativeCpfQlimReport, QlimOptions,
    RemoteGroupStatus, RemoteVoltageGroup, RemoteVoltageMember,
};

use super::grid::PowerGrid;

pub(crate) fn parse_augmented_backend(value: &str) -> PyResult<AugmentedBackend> {
    match value {
        "global" => Ok(AugmentedBackend::Global),
        "schur" => Ok(AugmentedBackend::Schur),
        _ => Err(PyValueError::new_err("backend must be 'global' or 'schur'")),
    }
}

pub(crate) fn parse_augmented_init(value: &str) -> PyResult<AugmentedInit> {
    match value {
        "source" => Ok(AugmentedInit::Source),
        "base-ac" => Ok(AugmentedInit::BaseAc),
        _ => Err(PyValueError::new_err(
            "initialization must be 'source' or 'base-ac'",
        )),
    }
}

fn bus_status_str(s: BusQStatus) -> &'static str {
    match s {
        BusQStatus::Pq => "PQ",
        BusQStatus::Pv => "PV",
        BusQStatus::QMin => "QMin",
        BusQStatus::QMax => "QMax",
        BusQStatus::RemoteControlledGen => "RemoteControlledGen",
        BusQStatus::Slack => "Slack",
    }
}

fn remote_status_str(s: RemoteGroupStatus) -> &'static str {
    match s {
        RemoteGroupStatus::Regulating => "Regulating",
        RemoteGroupStatus::AllAtQMin => "AllAtQMin",
        RemoteGroupStatus::AllAtQMax => "AllAtQMax",
        RemoteGroupStatus::Conflicting => "Conflicting",
    }
}

/// Participating generator specification for a coordinated remote voltage group.
///
/// Reactive power follows `Q_i(lambda) = clip(q0_mvar + alpha * lambda, q_min_mvar, q_max_mvar)`.
#[pyclass(name = "RemoteVoltageMember")]
#[derive(Clone, Debug)]
pub struct PyRemoteVoltageMember {
    #[pyo3(get, set)]
    pub bus: usize,
    #[pyo3(get, set)]
    pub alpha: f64,
    #[pyo3(get, set)]
    pub q_min_mvar: f64,
    #[pyo3(get, set)]
    pub q_max_mvar: f64,
    #[pyo3(get, set)]
    pub q0_mvar: Option<f64>,
}

#[pymethods]
impl PyRemoteVoltageMember {
    #[new]
    #[pyo3(signature = (bus, alpha=1.0, *, q_min_mvar=f64::NEG_INFINITY, q_max_mvar=f64::INFINITY, q0_mvar=None))]
    fn new(
        bus: usize,
        alpha: f64,
        q_min_mvar: f64,
        q_max_mvar: f64,
        q0_mvar: Option<f64>,
    ) -> PyResult<Self> {
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(PyValueError::new_err("alpha must be finite and positive"));
        }
        if q_min_mvar > q_max_mvar {
            return Err(PyValueError::new_err("q_min_mvar must be <= q_max_mvar"));
        }
        Ok(Self {
            bus,
            alpha,
            q_min_mvar,
            q_max_mvar,
            q0_mvar,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "RemoteVoltageMember(bus={}, alpha={}, q_min_mvar={}, q_max_mvar={}, q0_mvar={:?})",
            self.bus, self.alpha, self.q_min_mvar, self.q_max_mvar, self.q0_mvar
        )
    }
}

/// Coordinated remote voltage regulation group targeting a single remote bus.
#[pyclass(name = "RemoteVoltageGroup")]
#[derive(Clone, Debug)]
pub struct PyRemoteVoltageGroup {
    #[pyo3(get, set)]
    pub target_bus: usize,
    #[pyo3(get, set)]
    pub v_set_pu: f64,
    #[pyo3(get, set)]
    pub members: Vec<PyRemoteVoltageMember>,
}

#[pymethods]
impl PyRemoteVoltageGroup {
    #[new]
    #[pyo3(signature = (target_bus, v_set_pu, members))]
    fn new(
        target_bus: usize,
        v_set_pu: f64,
        members: Vec<PyRemoteVoltageMember>,
    ) -> PyResult<Self> {
        if !v_set_pu.is_finite() || v_set_pu <= 0.0 {
            return Err(PyValueError::new_err(
                "v_set_pu must be finite and positive",
            ));
        }
        if members.is_empty() {
            return Err(PyValueError::new_err(
                "RemoteVoltageGroup must contain at least one member",
            ));
        }
        Ok(Self {
            target_bus,
            v_set_pu,
            members,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "RemoteVoltageGroup(target_bus={}, v_set_pu={}, members={})",
            self.target_bus,
            self.v_set_pu,
            self.members.len()
        )
    }
}

/// Per-group remote voltage regulation outcome.
#[pyclass(name = "RemoteGroupResult")]
#[derive(Clone, Debug)]
pub struct PyRemoteGroupResult {
    #[pyo3(get)]
    pub target_bus: usize,
    #[pyo3(get)]
    pub v_set_pu: f64,
    #[pyo3(get)]
    pub v_actual_pu: f64,
    #[pyo3(get)]
    pub lambda_pu: f64,
    #[pyo3(get)]
    pub status: &'static str,
    #[pyo3(get)]
    pub member_q_mvar: Vec<(usize, f64)>,
}

#[pymethods]
impl PyRemoteGroupResult {
    fn __repr__(&self) -> String {
        format!(
            "RemoteGroupResult(target_bus={}, v_set_pu={:.6}, v_actual_pu={:.6}, status='{}')",
            self.target_bus, self.v_set_pu, self.v_actual_pu, self.status
        )
    }
}

/// Result report returned by [`Study::run`]. Truthy iff converged.
#[pyclass(name = "QlimReport")]
pub struct Report {
    inner: crate::qlim::QlimReport,
    sbase: f64,
}

#[pymethods]
impl Report {
    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations
    }

    #[getter]
    fn factorizations(&self) -> usize {
        self.inner.factorizations
    }

    #[getter]
    fn extra_resolves(&self) -> usize {
        self.inner.extra_resolves
    }

    #[getter]
    fn max_residual(&self) -> f64 {
        self.inner.max_residual
    }

    #[getter]
    fn max_border_size(&self) -> usize {
        self.inner.max_border_size
    }

    #[getter]
    fn promoted_buses(&self) -> usize {
        self.inner.promoted_buses
    }

    #[getter]
    fn error(&self) -> Option<&str> {
        self.inner.error.as_deref()
    }

    #[getter]
    fn voltage<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<num_complex::Complex64>> {
        self.inner.voltage.as_slice().to_vec().into_pyarray(py)
    }

    #[getter]
    fn vm_pu<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.inner
            .voltage
            .iter()
            .map(|v| v.norm())
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    #[getter]
    fn va_degree<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.inner
            .voltage
            .iter()
            .map(|v| v.arg().to_degrees())
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    #[getter]
    fn bus_status(&self) -> Vec<&'static str> {
        self.inner
            .bus_status
            .iter()
            .copied()
            .map(bus_status_str)
            .collect()
    }

    #[getter]
    fn bus_q_gen_mvar<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.inner.bus_q_gen_mvar.clone().into_pyarray(py)
    }

    #[getter]
    fn remote_groups(&self) -> Vec<PyRemoteGroupResult> {
        self.inner
            .remote_groups
            .iter()
            .map(|rg| PyRemoteGroupResult {
                target_bus: rg.target_bus_index,
                v_set_pu: rg.v_set_pu,
                v_actual_pu: rg.v_actual_pu,
                lambda_pu: rg.lambda,
                status: remote_status_str(rg.status),
                member_q_mvar: rg
                    .member_q_pu
                    .iter()
                    .map(|&(b, q_pu)| (b, q_pu * self.sbase))
                    .collect(),
            })
            .collect()
    }

    #[getter]
    fn elapsed_seconds(&self) -> f64 {
        self.inner.elapsed.as_secs_f64()
    }

    #[getter]
    fn elapsed_ms(&self) -> f64 {
        self.inner.elapsed.as_secs_f64() * 1e3
    }

    #[getter]
    fn timings_ms<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let t = &self.inner.timings;
        let d = PyDict::new(py);
        d.set_item("assemble", t.assemble.as_secs_f64() * 1e3)?;
        d.set_item("factor", t.factor.as_secs_f64() * 1e3)?;
        d.set_item("resolve", t.resolve.as_secs_f64() * 1e3)?;
        d.set_item("schur", t.schur.as_secs_f64() * 1e3)?;
        d.set_item("promote", t.promote.as_secs_f64() * 1e3)?;
        Ok(d)
    }

    fn __bool__(&self) -> bool {
        self.inner.converged
    }

    fn __repr__(&self) -> String {
        format!(
            "QlimReport(converged={}, iterations={}, max_border_size={}, promoted_buses={}, max_residual={:.3e}, elapsed_ms={:.3})",
            self.inner.converged,
            self.inner.iterations,
            self.inner.max_border_size,
            self.inner.promoted_buses,
            self.inner.max_residual,
            self.inner.elapsed.as_secs_f64() * 1e3,
        )
    }
}

/// Reusable isolated study for Augmented Power Flow and CPF (`Global` or `Schur`).
#[pyclass(name = "QlimStudy", unsendable)]
pub struct Study {
    owner: Py<PowerGrid>,
    study: AugmentedStudy,
    sbase: f64,
}

#[pymethods]
impl Study {
    #[pyo3(signature = (
        *,
        tol=1e-8,
        max_iter=50,
        gamma_scale=1.0,
        enable_local_qlim=true,
        allow_pv_release=true,
        qlim_activation_tol=0.5,
        schur_damping=1e-10,
        use_multi_rhs=true,
        use_fused_schur=true,
        multi_rhs_strip_bytes=4 * 1024 * 1024,
        enable_adaptive_promotion=false,
        promote_k_cap=48,
        promote_z_budget_bytes=6 * 1024 * 1024,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        tol: f64,
        max_iter: usize,
        gamma_scale: f64,
        enable_local_qlim: bool,
        allow_pv_release: bool,
        qlim_activation_tol: f64,
        schur_damping: f64,
        use_multi_rhs: bool,
        use_fused_schur: bool,
        multi_rhs_strip_bytes: usize,
        enable_adaptive_promotion: bool,
        promote_k_cap: usize,
        promote_z_budget_bytes: usize,
    ) -> PyResult<Report> {
        let options = QlimOptions {
            tol,
            max_iter,
            gamma_scale,
            enable_local_qlim,
            allow_pv_release,
            qlim_activation_tol,
            schur_damping,
            use_multi_rhs,
            use_fused_schur,
            multi_rhs_strip_bytes,
            enable_adaptive_promotion,
            promote_k_cap,
            promote_z_budget_bytes,
            ..Default::default()
        };
        options.validate().map_err(PyValueError::new_err)?;
        let inner = self
            .study
            .run_pf(options)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Report {
            inner,
            sbase: self.sbase,
        })
    }

    /// Trace a Q-limited / RVC-regulated continuation PV curve inside this isolated study.
    #[pyo3(signature = (
        *,
        tol = 1e-6,
        step0 = 0.2,
        step_max = 1.0,
        step_min = 1e-3,
        step_grow = 1.3,
        step_shrink = 0.5,
        max_corr_iter = 10,
        max_points = 300,
        base_max_iter = 100,
        enable_local_qlim = true,
        allow_pv_release = true,
        gamma_scale = 1.0,
        use_multi_rhs = true,
        base_lambda = 1.0,
        trace_lower_branch_points = 0,
        track_spectral = false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn run_cpf(
        &mut self,
        tol: f64,
        step0: f64,
        step_max: f64,
        step_min: f64,
        step_grow: f64,
        step_shrink: f64,
        max_corr_iter: usize,
        max_points: usize,
        base_max_iter: usize,
        enable_local_qlim: bool,
        allow_pv_release: bool,
        gamma_scale: f64,
        use_multi_rhs: bool,
        base_lambda: f64,
        trace_lower_branch_points: usize,
        track_spectral: bool,
    ) -> PyResult<PyCpfQlimReport> {
        let options = CpfQlimOptions {
            cpf: CpfOptions {
                tol,
                step0,
                step_max,
                step_min,
                step_grow,
                step_shrink,
                max_corr_iter,
                max_points,
                base_max_iter,
            },
            enable_local_qlim,
            allow_pv_release,
            gamma_scale,
            use_multi_rhs,
            base_lambda,
            trace_lower_branch_points,
            track_spectral,
        };
        options.validate().map_err(PyValueError::new_err)?;
        let inner = self
            .study
            .run_cpf(options)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyCpfQlimReport { inner })
    }

    /// Update the voltage setpoint of remote control group `group_idx` without rebuilding matrices.
    fn set_remote_setpoint(&mut self, group_idx: usize, v_set_pu: f64) -> PyResult<()> {
        if group_idx >= self.num_remote_groups() {
            return Err(PyValueError::new_err(format!(
                "group_idx {} out of bounds for {} remote groups",
                group_idx,
                self.num_remote_groups()
            )));
        }
        if !v_set_pu.is_finite() || v_set_pu <= 0.0 {
            return Err(PyValueError::new_err(
                "v_set_pu must be finite and positive",
            ));
        }
        self.study.set_remote_setpoint(group_idx, v_set_pu);
        Ok(())
    }

    /// Clear cached symbolic and numeric linear solver factors inside the study.
    fn reset(&mut self) {
        self.study.reset_solver();
    }

    /// Write the most recent converged voltage back into the source [`PowerGrid`].
    fn apply(&self, py: Python<'_>) {
        let mut grid = self.owner.borrow_mut(py);
        if self.study.apply_to_world(grid.inner.world_mut()) {
            grid.mark_post_process_dirty();
        }
    }

    #[getter]
    fn backend(&self) -> &'static str {
        self.study.backend().as_str()
    }

    #[getter]
    fn initialization(&self) -> &'static str {
        match self.study.prepared().initialization() {
            AugmentedInit::Source => "source",
            AugmentedInit::BaseAc => "base-ac",
        }
    }

    #[getter]
    fn owner(&self, py: Python<'_>) -> Py<PowerGrid> {
        self.owner.clone_ref(py)
    }

    #[getter]
    fn num_buses(&self) -> usize {
        self.study.prepared().num_buses()
    }

    #[getter]
    fn num_local_pv(&self) -> usize {
        self.study.prepared().num_local_pv()
    }

    #[getter]
    fn num_remote_groups(&self) -> usize {
        self.study.prepared().num_remote_groups()
    }

    #[getter]
    fn sbase(&self) -> f64 {
        self.sbase
    }

    fn __repr__(&self) -> String {
        format!(
            "QlimStudy(backend='{}', num_buses={}, num_local_pv={}, num_remote_groups={}, sbase={})",
            self.backend(),
            self.num_buses(),
            self.num_local_pv(),
            self.num_remote_groups(),
            self.sbase,
        )
    }
}

/// Report returned by unified Box-MCP CPF (`QlimStudy.run_cpf` / `PowerGrid.run_cpf_qlim`).
#[pyclass(name = "CpfQlimReport")]
pub struct PyCpfQlimReport {
    pub(crate) inner: NativeCpfQlimReport,
}

#[pymethods]
impl PyCpfQlimReport {
    #[getter]
    fn passed_nose(&self) -> bool {
        self.inner.passed_nose()
    }

    #[getter]
    fn lambda_max(&self) -> f64 {
        self.inner.lambda_max()
    }

    #[getter]
    fn stop_reason(&self) -> &'static str {
        self.inner.stop_reason()
    }

    #[getter]
    fn bifurcation_type(&self) -> &'static str {
        match &self.inner.bifurcation {
            BifurcationType::None => "none",
            BifurcationType::SaddleNode => "snb",
            BifurcationType::LimitInduced { .. } => "lib",
        }
    }

    #[getter]
    fn trigger_buses(&self) -> Vec<usize> {
        match &self.inner.bifurcation {
            BifurcationType::LimitInduced { trigger_buses } => trigger_buses.clone(),
            _ => Vec::new(),
        }
    }

    #[getter]
    fn nose(&self) -> Option<super::cpf::Nose> {
        self.inner.nose.as_ref().map(|n| super::cpf::Nose {
            lambda: n.lambda,
            voltage: n.voltage.as_slice().to_vec(),
        })
    }

    #[getter]
    fn lambda_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner
            .points
            .iter()
            .map(|p| p.lambda)
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    #[getter]
    fn voltages<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<num_complex::Complex64>>> {
        let rows = self
            .inner
            .points
            .iter()
            .map(|p| p.voltage.as_slice().to_vec())
            .collect::<Vec<_>>();
        PyArray2::from_vec2(py, &rows)
            .map_err(|e| PyValueError::new_err(format!("CPF voltage matrix mismatch: {e}")))
    }

    #[getter]
    fn corrector_iterations<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u64>> {
        self.inner
            .points
            .iter()
            .map(|p| p.corrector_iterations as u64)
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    #[getter]
    fn clamped_qmax<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u64>> {
        self.inner
            .points
            .iter()
            .map(|p| p.clamped_qmax as u64)
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    #[getter]
    fn clamped_qmin<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u64>> {
        self.inner
            .points
            .iter()
            .map(|p| p.clamped_qmin as u64)
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    #[getter]
    fn active_border_k<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u64>> {
        self.inner
            .points
            .iter()
            .map(|p| p.active_border_k as u64)
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    #[getter]
    fn t_lambda<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner
            .points
            .iter()
            .map(|p| p.t_lambda)
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    #[getter]
    fn sigma_min_j0<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner
            .points
            .iter()
            .map(|p| p.sigma_min_j0.unwrap_or(f64::NAN))
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    #[getter]
    fn sigma_min_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner
            .points
            .iter()
            .map(|p| p.sigma_min_s.unwrap_or(f64::NAN))
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    #[getter]
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let stats = PyDict::new(py);
        stats.set_item("factorizations", self.inner.stats.factorizations)?;
        stats.set_item("resolves", self.inner.stats.resolves)?;
        stats.set_item("elapsed_seconds", self.inner.stats.elapsed.as_secs_f64())?;
        Ok(stats)
    }

    fn __repr__(&self) -> String {
        format!(
            "CpfQlimReport(points={}, passed_nose={}, bifurcation='{}', lambda_max={:.5}, stop_reason='{}')",
            self.inner.points.len(),
            self.inner.passed_nose(),
            self.bifurcation_type(),
            self.inner.lambda_max(),
            self.inner.stop_reason(),
        )
    }
}

pub(crate) fn grid_sbase(grid: &crate::basic::ecs::network::PowerGrid) -> f64 {
    grid.world()
        .get_resource::<PFCommonData>()
        .map(|c| c.sbase)
        .unwrap_or(100.0)
}

pub(crate) fn to_native_groups(
    remote_groups: Option<Vec<PyRemoteVoltageGroup>>,
    sbase: f64,
) -> Vec<RemoteVoltageGroup> {
    remote_groups
        .unwrap_or_default()
        .into_iter()
        .map(|grp| RemoteVoltageGroup {
            target_bus_index: grp.target_bus,
            v_set_pu: grp.v_set_pu,
            members: grp
                .members
                .into_iter()
                .map(|m| RemoteVoltageMember {
                    bus_index: m.bus,
                    alpha: m.alpha,
                    q0_pu: m.q0_mvar.map(|q| q / sbase),
                    q_min_pu: m.q_min_mvar / sbase,
                    q_max_pu: m.q_max_mvar / sbase,
                })
                .collect(),
        })
        .collect()
}

pub fn prepare(
    grid: Py<PowerGrid>,
    py: Python<'_>,
    remote_groups: Option<Vec<PyRemoteVoltageGroup>>,
    backend: &str,
    initialization: &str,
) -> PyResult<Study> {
    let backend = parse_augmented_backend(backend)?;
    let init = parse_augmented_init(initialization)?;
    let mut g = grid.borrow_mut(py);
    let sbase = grid_sbase(&g.inner);
    let native_groups = to_native_groups(remote_groups, sbase);
    let prepared = prepare_augmented_with(g.inner.world_mut(), &native_groups, init)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let study = prepared.study(backend);
    drop(g);
    Ok(Study {
        owner: grid,
        study,
        sbase,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn run_cpf_on_grid(
    grid: &mut crate::basic::ecs::network::PowerGrid,
    tol: f64,
    step0: f64,
    step_max: f64,
    step_min: f64,
    step_grow: f64,
    step_shrink: f64,
    max_corr_iter: usize,
    max_points: usize,
    base_max_iter: usize,
    enable_local_qlim: bool,
    remote_groups: Option<Vec<PyRemoteVoltageGroup>>,
    allow_pv_release: bool,
    gamma_scale: f64,
    use_multi_rhs: bool,
    base_lambda: f64,
    trace_lower_branch_points: usize,
    track_spectral: bool,
    backend: &str,
) -> PyResult<PyCpfQlimReport> {
    let backend = parse_augmented_backend(backend)?;
    let options = CpfQlimOptions {
        cpf: CpfOptions {
            tol,
            step0,
            step_max,
            step_min,
            step_grow,
            step_shrink,
            max_corr_iter,
            max_points,
            base_max_iter,
        },
        enable_local_qlim,
        allow_pv_release,
        gamma_scale,
        use_multi_rhs,
        base_lambda,
        trace_lower_branch_points,
        track_spectral,
    };
    options.validate().map_err(PyValueError::new_err)?;
    let sbase = grid_sbase(grid);
    let native_groups = to_native_groups(remote_groups, sbase);
    let inner = grid
        .run_augmented_cpf(options, &native_groups, backend)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyCpfQlimReport { inner })
}
