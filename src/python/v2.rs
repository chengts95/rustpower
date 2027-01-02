//! Python bindings for the RustPower v2 3-Tier Architecture (`rustpower.v2`).
//!
//! Exposes four clean, orthogonal concepts aligned 1:1 with RustPower v2:
//! - [`PyCase`] (`Case`): Tier-1 physical network, constraints, and optional `BusGeo` coordinates.
//! - [`PySimState`] (`SimState`): Tier-2 forkable warm-start / Monte Carlo / QSTS state.
//! - [`PySimResult`] (`SimResult`): Tier-3 read-only columnar results (NumPy-ready).
//! - [`PySolver`] (`Solver`): Compiled v2 power-flow engine (`KronHost`) with zero-recompile
//!   `step()`, upgraded cold-start `init_with_dc`, and Global / Wavefront-Schur backends.

use std::collections::HashMap;
use std::path::Path;

use bevy_ecs::prelude::*;
use num_complex::Complex64;
use numpy::{IntoPyArray, PyArray1};
use pyo3::{
    exceptions::{PyIOError, PyRuntimeError, PyValueError},
    prelude::*,
    types::PyDict,
};

use crate::basic::ecs::elements::{
    BusGeo, BusID, LineParams, PFCommonData, PiBranch, Port4MatPatch, Trafo3W, TransformerDevice,
};
use crate::basic::solver::DefaultSolver;
use crate::io::pandapower::{Network, load_csv_zip, load_pandapower_json};
use crate::kron_ecs::{
    GlobalAugmentedMatrixPlugin, HostSolveOptions, KronHost, KronHostBuilder, QlimControlConfig,
    SimResult, SimState, SubstructurePolicy, V2CaseExportOptions,
    build_v2_case_world_from_pandapower, build_v2_case_world_from_psse_raw, load_v2_case,
    save_v2_case_with_options,
};

fn build_export_options(
    preset: &str,
    import_q_limits: bool,
    lift_gsu: Option<bool>,
    drop_oos: Option<bool>,
    strip_cached_patches: bool,
    sanitize_negative_i0: bool,
    name: Option<String>,
    coord_crs: Option<String>,
) -> PyResult<V2CaseExportOptions> {
    let mut opts = match preset {
        "solver" | "default" => V2CaseExportOptions::default(),
        "editor" | "game" => V2CaseExportOptions::for_editor(),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown preset '{other}' (expected 'solver' or 'editor')"
            )));
        }
    };
    opts.import_q_limits = import_q_limits;
    if let Some(v) = lift_gsu {
        opts.lift_degree1_gsu_plants = v;
    }
    if let Some(v) = drop_oos {
        opts.drop_out_of_service = v;
    }
    opts.strip_cached_patches = strip_cached_patches;
    opts.sanitize_negative_i0 = sanitize_negative_i0;
    opts.name = name;
    opts.coord_crs = coord_crs;
    Ok(opts)
}

fn extract_pandapower_network(obj: &Bound<'_, PyAny>) -> PyResult<Network> {
    if let Ok(net_ref) = obj.extract::<PyRef<'_, Network>>() {
        return Ok(net_ref.clone());
    }
    let mut net = Network::default();
    net.from_pp_net(obj.clone())?;
    Ok(net)
}

/// Tier-2 forkable simulation state (`SimState`): warm-start voltages, incremental power deltas,
/// setpoint overrides, Q-limit overrides, and storage SoC.
#[pyclass(name = "SimState")]
#[derive(Clone, Debug, Default)]
pub struct PySimState {
    pub(crate) inner: SimState,
}

#[pymethods]
impl PySimState {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Load a Tier-2 `SimState` from `.toml`, `.msgpack`, or `.zip` (auto-dispatched by extension).
    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        SimState::load(path)
            .map(|inner| Self { inner })
            .map_err(PyIOError::new_err)
    }

    /// Save this Tier-2 `SimState` to `.toml`, `.msgpack`, or `.zip` (auto-dispatched by extension).
    fn save(&self, path: &str) -> PyResult<()> {
        self.inner.save(path).map_err(PyIOError::new_err)
    }

    /// Return an independent clone for Monte Carlo / QSTS branching.
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }

    /// Set warm-start voltage magnitude (p.u.) and phase angle (degrees) for `bus_id`.
    #[pyo3(signature = (bus_id, vm_pu, va_deg=0.0))]
    fn set_bus_voltage(&mut self, bus_id: i64, vm_pu: f64, va_deg: f64) {
        let v_pu = Complex64::from_polar(vm_pu, va_deg.to_radians());
        if let Some(entry) = self.inner.bus_voltages.iter_mut().find(|x| x.bus == bus_id) {
            entry.v_pu = v_pu;
        } else {
            self.inner
                .bus_voltages
                .push(crate::kron_ecs::VBusState { bus: bus_id, v_pu });
        }
    }

    /// Set incremental active/reactive injection delta on `bus_id` (in MW / MVAr).
    #[pyo3(signature = (bus_id, dp_mw, dq_mvar=0.0, sbase_mva=100.0))]
    fn set_injection_delta(&mut self, bus_id: i64, dp_mw: f64, dq_mvar: f64, sbase_mva: f64) {
        self.inner.set_injection_delta(
            bus_id,
            Complex64::new(dp_mw / sbase_mva, dq_mvar / sbase_mva),
        );
    }

    /// Override voltage magnitude setpoint (p.u.) on a PV / Slack bus.
    fn set_vm_setpoint(&mut self, bus_id: i64, vm_pu: f64) {
        self.inner.set_setpoint(bus_id, Some(vm_pu), None);
    }

    /// Override reactive power limits (MVAr) on `bus_id`.
    #[pyo3(signature = (bus_id, q_min_mvar, q_max_mvar, enforce=true, sbase_mva=100.0))]
    fn set_qlim(
        &mut self,
        bus_id: i64,
        q_min_mvar: f64,
        q_max_mvar: f64,
        enforce: bool,
        sbase_mva: f64,
    ) {
        self.inner.set_qlimit(
            bus_id,
            q_min_mvar / sbase_mva,
            q_max_mvar / sbase_mva,
            enforce,
        );
    }

    /// Set state-of-charge for storage `asset_id`.
    fn set_storage_soc(&mut self, asset_id: u64, soc: f64) {
        self.inner.set_storage_soc(asset_id, soc);
    }

    #[getter]
    fn n_bus_voltages(&self) -> usize {
        self.inner.bus_voltages.len()
    }

    #[getter]
    fn bus_ids<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.inner
            .bus_voltages
            .iter()
            .map(|b| b.bus)
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    #[getter]
    fn vm_pu<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner
            .bus_voltages
            .iter()
            .map(|b| b.v_pu.norm())
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    #[getter]
    fn va_deg<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner
            .bus_voltages
            .iter()
            .map(|b| b.v_pu.arg().to_degrees())
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    #[getter]
    fn v_complex<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<Complex64>> {
        self.inner
            .bus_voltages
            .iter()
            .map(|b| b.v_pu)
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    fn __repr__(&self) -> String {
        format!(
            "SimState(bus_voltages={}, injection_overrides={}, setpoint_overrides={})",
            self.inner.bus_voltages.len(),
            self.inner.injection_overrides.len(),
            self.inner.setpoint_overrides.len(),
        )
    }
}

/// Tier-3 read-only columnar simulation results (`SimResult`). Truthy iff `converged`.
#[pyclass(name = "SimResult")]
#[derive(Clone, Debug)]
pub struct PySimResult {
    pub(crate) inner: SimResult,
}

#[pymethods]
impl PySimResult {
    /// Load a Tier-3 `SimResult` from `.toml`, `.msgpack`, or `.zip`.
    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        SimResult::load(path)
            .map(|inner| Self { inner })
            .map_err(PyIOError::new_err)
    }

    /// Save this Tier-3 `SimResult` to `.toml`, `.msgpack`, or `.zip`.
    fn save(&self, path: &str) -> PyResult<()> {
        self.inner.save(path).map_err(PyIOError::new_err)
    }

    fn __bool__(&self) -> bool {
        self.inner.diagnostics.converged
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.diagnostics.converged
    }

    #[getter]
    fn iterations(&self) -> u64 {
        self.inner.diagnostics.iterations
    }

    #[getter]
    fn max_mismatch(&self) -> f64 {
        self.inner.diagnostics.max_mismatch
    }

    #[getter]
    fn elapsed_ms(&self) -> f64 {
        self.inner.diagnostics.elapsed_ms
    }

    #[getter]
    fn symbolic_builds(&self) -> u64 {
        self.inner.diagnostics.symbolic_builds
    }

    #[getter]
    fn bus_ids<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.inner
            .buses
            .iter()
            .map(|b| b.bus)
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    #[getter]
    fn vm_pu<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner
            .buses
            .iter()
            .map(|b| b.v_pu.norm())
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    #[getter]
    fn va_deg<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner
            .buses
            .iter()
            .map(|b| b.v_pu.arg().to_degrees())
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    #[getter]
    fn v_complex<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<Complex64>> {
        self.inner
            .buses
            .iter()
            .map(|b| b.v_pu)
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    #[getter]
    fn p_net_pu<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner
            .buses
            .iter()
            .map(|b| b.s_net_pu.re)
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    #[getter]
    fn q_net_pu<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner
            .buses
            .iter()
            .map(|b| b.s_net_pu.im)
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    #[getter]
    fn p_react_pu<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner
            .buses
            .iter()
            .map(|b| b.p_react_pu)
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    #[getter]
    fn q_react_pu<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner
            .buses
            .iter()
            .map(|b| b.q_react_pu)
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    /// Bus reactive status codes: `0 = PQ`, `1 = PV`, `2 = QMin`, `3 = QMax`.
    #[getter]
    fn q_status<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        self.inner
            .buses
            .iter()
            .map(|b| b.q_status)
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    /// Look up the converged complex voltage on `bus_id` (or `None` if absent).
    fn bus_voltage<'py>(
        &self,
        py: Python<'py>,
        bus_id: i64,
    ) -> Option<Bound<'py, pyo3::types::PyComplex>> {
        self.inner
            .bus_voltage(bus_id)
            .map(|v| pyo3::types::PyComplex::from_doubles(py, v.re, v.im))
    }

    /// Diagnostics dictionary (`converged`, `iterations`, `max_mismatch`, `elapsed_ms`, `symbolic_builds`).
    #[getter]
    fn diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let diag = self.inner.diagnostics;
        d.set_item("converged", diag.converged)?;
        d.set_item("iterations", diag.iterations)?;
        d.set_item("max_mismatch", diag.max_mismatch)?;
        d.set_item("k_max", diag.k_max)?;
        d.set_item("symbolic_builds", diag.symbolic_builds)?;
        d.set_item("elapsed_ms", diag.elapsed_ms)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        let d = self.inner.diagnostics;
        format!(
            "SimResult(converged={}, iterations={}, buses={}, max_mismatch={:.3e}, elapsed_ms={:.2})",
            d.converged,
            d.iterations,
            self.inner.buses.len(),
            d.max_mismatch,
            d.elapsed_ms,
        )
    }
}

/// Tier-1 physical power-system case (`Case`): buses, branches, constraints, and `BusGeo`.
#[pyclass(name = "Case", unsendable)]
pub struct PyCase {
    pub(crate) world: World,
    pub(crate) initial_state: Option<SimState>,
    pub(crate) export_opts: V2CaseExportOptions,
}

#[pymethods]
impl PyCase {
    /// Load a Tier-1 v2 `Case` from `.toml`, `.msgpack`, or `.zip` (auto-dispatched by extension).
    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        let world = load_v2_case(path).map_err(PyIOError::new_err)?;
        Ok(Self {
            world,
            initial_state: None,
            export_opts: V2CaseExportOptions::default(),
        })
    }

    /// Import a `pandapower` network object (or `rustpower.Network`) into a clean v2 `Case`.
    #[staticmethod]
    #[pyo3(signature = (
        net,
        *,
        preset="solver",
        import_q_limits=true,
        lift_gsu=None,
        drop_oos=None,
        strip_cached_patches=true,
        sanitize_negative_i0=true,
        name=None,
        coord_crs=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn from_pandapower(
        net: Bound<'_, PyAny>,
        preset: &str,
        import_q_limits: bool,
        lift_gsu: Option<bool>,
        drop_oos: Option<bool>,
        strip_cached_patches: bool,
        sanitize_negative_i0: bool,
        name: Option<String>,
        coord_crs: Option<String>,
    ) -> PyResult<Self> {
        let opts = build_export_options(
            preset,
            import_q_limits,
            lift_gsu,
            drop_oos,
            strip_cached_patches,
            sanitize_negative_i0,
            name,
            coord_crs,
        )?;
        let pp = extract_pandapower_network(&net)?;
        let (world, report) =
            build_v2_case_world_from_pandapower(&pp, &opts).map_err(PyRuntimeError::new_err)?;
        let initial_state = if report.initial_state.bus_voltages.is_empty() {
            None
        } else {
            Some(report.initial_state)
        };
        Ok(Self {
            world,
            initial_state,
            export_opts: opts,
        })
    }

    /// Import a PSS/E v33 `.raw` file directly into a clean v2 `Case` (with native `PiBranch` & `Trafo3W`).
    #[staticmethod]
    #[pyo3(signature = (
        raw_path,
        *,
        preset="solver",
        import_q_limits=true,
        lift_gsu=None,
        drop_oos=None,
        strip_cached_patches=true,
        name=None,
        coord_crs=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn from_psse_raw(
        raw_path: &str,
        preset: &str,
        import_q_limits: bool,
        lift_gsu: Option<bool>,
        drop_oos: Option<bool>,
        strip_cached_patches: bool,
        name: Option<String>,
        coord_crs: Option<String>,
    ) -> PyResult<Self> {
        let opts = build_export_options(
            preset,
            import_q_limits,
            lift_gsu,
            drop_oos,
            strip_cached_patches,
            true,
            name,
            coord_crs,
        )?;
        let (world, report) =
            build_v2_case_world_from_psse_raw(raw_path, &opts).map_err(PyRuntimeError::new_err)?;
        let initial_state = if report.initial_state.bus_voltages.is_empty() {
            None
        } else {
            Some(report.initial_state)
        };
        Ok(Self {
            world,
            initial_state,
            export_opts: opts,
        })
    }

    /// Save this Tier-1 `Case` to `.toml`, `.msgpack`, or `.zip` (auto-dispatched by extension).
    #[pyo3(signature = (path, *, name=None, coord_crs=None))]
    fn save(
        &mut self,
        path: &str,
        name: Option<String>,
        coord_crs: Option<String>,
    ) -> PyResult<()> {
        let mut opts = self.export_opts.clone();
        if name.is_some() {
            opts.name = name;
        }
        if coord_crs.is_some() {
            opts.coord_crs = coord_crs;
        }
        save_v2_case_with_options(&mut self.world, path, &opts).map_err(PyIOError::new_err)
    }

    /// Attach or update `BusGeo(x, y)` coordinates on a single bus by `BusID`.
    fn set_bus_geo(&mut self, bus_id: i64, x: f64, y: f64) -> PyResult<bool> {
        if !x.is_finite() || !y.is_finite() {
            return Err(PyValueError::new_err("x and y coordinates must be finite"));
        }
        let target: Option<Entity> = {
            let mut q = self.world.query::<(Entity, &BusID)>();
            q.iter(&self.world)
                .find_map(|(e, bid)| (bid.0 == bus_id).then_some(e))
        };
        if let Some(ent) = target {
            self.world.entity_mut(ent).insert(BusGeo { x, y });
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Bulk-attach `BusGeo(x, y)` coordinates from parallel lists `(bus_ids, xs, ys)`.
    fn set_bus_geo_bulk(
        &mut self,
        bus_ids: Vec<i64>,
        xs: Vec<f64>,
        ys: Vec<f64>,
    ) -> PyResult<usize> {
        if bus_ids.len() != xs.len() || bus_ids.len() != ys.len() {
            return Err(PyValueError::new_err(
                "bus_ids, xs, and ys must have identical lengths",
            ));
        }
        let mut by_id: HashMap<i64, Entity> = HashMap::new();
        {
            let mut q = self.world.query::<(Entity, &BusID)>();
            for (e, bid) in q.iter(&self.world) {
                by_id.insert(bid.0, e);
            }
        }
        let mut updated = 0usize;
        for ((bid, x), y) in bus_ids.into_iter().zip(xs).zip(ys) {
            if !x.is_finite() || !y.is_finite() {
                continue;
            }
            if let Some(&ent) = by_id.get(&bid) {
                self.world.entity_mut(ent).insert(BusGeo { x, y });
                updated += 1;
            }
        }
        Ok(updated)
    }

    /// Optional Tier-2 initial warm-start state extracted when importing from pandapower / PSS/E.
    #[getter]
    fn initial_state(&self) -> Option<PySimState> {
        self.initial_state
            .as_ref()
            .map(|s| PySimState { inner: s.clone() })
    }

    #[getter]
    fn n_buses(&mut self) -> usize {
        self.world.query::<&BusID>().iter(&self.world).count()
    }

    #[getter]
    fn n_geo(&mut self) -> usize {
        self.world.query::<&BusGeo>().iter(&self.world).count()
    }

    #[getter]
    fn n_branches(&mut self) -> usize {
        self.world
            .query_filtered::<Entity, Or<(
                With<LineParams>,
                With<TransformerDevice>,
                With<PiBranch>,
                With<Port4MatPatch>,
                With<Trafo3W>,
            )>>()
            .iter(&self.world)
            .count()
    }

    #[getter]
    fn sbase_mva(&self) -> f64 {
        self.world
            .get_resource::<PFCommonData>()
            .map_or(100.0, |c| c.sbase)
    }

    #[getter]
    fn bus_ids<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let mut ids: Vec<i64> = self
            .world
            .query::<&BusID>()
            .iter(&self.world)
            .map(|b| b.0)
            .collect();
        ids.sort_unstable();
        ids.into_pyarray(py)
    }

    fn summary<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("n_buses", self.n_buses())?;
        d.set_item("n_branches", self.n_branches())?;
        d.set_item("n_geo", self.n_geo())?;
        d.set_item("sbase_mva", self.sbase_mva())?;
        d.set_item("has_initial_state", self.initial_state.is_some())?;
        Ok(d)
    }

    fn __repr__(&mut self) -> String {
        format!(
            "Case(buses={}, branches={}, geo={}, sbase_mva={})",
            self.n_buses(),
            self.n_branches(),
            self.n_geo(),
            self.sbase_mva(),
        )
    }
}

/// Compiled RustPower v2 power-flow engine (`Solver`).
///
/// Supports zero-recompile `step(state)` for Monte Carlo / QSTS workflows, upgraded cold-start
/// `init_with_dc=True`, and both `global` (5-Segment Native Global) and `schur` backends.
#[pyclass(name = "Solver", unsendable)]
pub struct PySolver {
    host: KronHost<DefaultSolver>,
}

#[pymethods]
impl PySolver {
    #[new]
    #[pyo3(signature = (
        case,
        *,
        backend="global",
        policy="dual_kron",
        gamma_scale=1.0,
        enable_local_qlim=true,
        allow_pv_release=true
    ))]
    fn new(
        case: &mut PyCase,
        backend: &str,
        policy: &str,
        gamma_scale: f64,
        enable_local_qlim: bool,
        allow_pv_release: bool,
    ) -> PyResult<Self> {
        let pol = match policy {
            "dual_kron" => SubstructurePolicy::DualKron,
            "flatten" => SubstructurePolicy::FlattenAll,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown policy '{other}' (expected 'dual_kron' or 'flatten')"
                )));
            }
        };
        let mut builder = KronHostBuilder::<DefaultSolver>::from_v2_case(&mut case.world, pol)
            .map_err(PyRuntimeError::new_err)?;
        match backend {
            "global" => {
                builder =
                    builder.add_plugin(GlobalAugmentedMatrixPlugin::<DefaultSolver>::default());
            }
            "schur" => {}
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown backend '{other}' (expected 'global' or 'schur')"
                )));
            }
        }
        let mut host = builder.build();
        host.world_mut().insert_resource(QlimControlConfig {
            gamma_scale,
            enable_local_qlim,
            allow_pv_release,
            ..Default::default()
        });
        Ok(Self { host })
    }

    /// Execute one power-flow step from an optional Tier-2 `SimState` and return `(SimState, SimResult)`.
    ///
    /// When `state` is `None` or carries no warm-start voltages, `init_with_dc=True` runs the
    /// upgraded loss-balanced signed-B DCPF + 1-step linearized Q-V cold-start automatically.
    #[pyo3(signature = (state=None, *, tol=1e-8, max_iter=30, init_with_dc=true))]
    fn step(
        &mut self,
        state: Option<&PySimState>,
        tol: f64,
        max_iter: usize,
        init_with_dc: bool,
    ) -> PyResult<(PySimState, PySimResult)> {
        let state_in = state.map(|s| s.inner.clone()).unwrap_or_default();
        let opts = HostSolveOptions {
            tol,
            max_iter,
            init_with_dc,
            ..Default::default()
        };
        let (st_out, res_out) = self
            .host
            .step(&state_in, &opts)
            .map_err(PyRuntimeError::new_err)?;
        Ok((PySimState { inner: st_out }, PySimResult { inner: res_out }))
    }

    /// Convenience shorthand for `step(state=None, ...)[1]`.
    #[pyo3(signature = (*, tol=1e-8, max_iter=30, init_with_dc=true))]
    fn solve(&mut self, tol: f64, max_iter: usize, init_with_dc: bool) -> PyResult<PySimResult> {
        let (_, res) = self.step(None, tol, max_iter, init_with_dc)?;
        Ok(res)
    }

    fn __repr__(&self) -> String {
        "Solver(rustpower.v2)".to_string()
    }
}

/// One-line exporter from a `pandapower` net, `rustpower.Network`, `rustpower.v2.Case`,
/// or file path (`*.raw`, `*.json`, `*.zip`) directly to a Tier-1 v2 archive (`.toml` / `.msgpack` / `.zip`).
///
/// Optionally writes a companion Tier-2 `SimState` when `state_path` is provided.
#[pyfunction]
#[pyo3(signature = (
    source,
    out_path,
    *,
    preset="editor",
    state_path=None,
    name=None,
    coord_crs=None,
    import_q_limits=true,
    lift_gsu=None,
    drop_oos=None,
    strip_cached_patches=true,
    sanitize_negative_i0=true
))]
#[allow(clippy::too_many_arguments)]
pub fn export_v2_case<'py>(
    py: Python<'py>,
    source: Bound<'py, PyAny>,
    out_path: &str,
    preset: &str,
    state_path: Option<&str>,
    name: Option<String>,
    coord_crs: Option<String>,
    import_q_limits: bool,
    lift_gsu: Option<bool>,
    drop_oos: Option<bool>,
    strip_cached_patches: bool,
    sanitize_negative_i0: bool,
) -> PyResult<Bound<'py, PyDict>> {
    // Case A: Already a `rustpower.v2.Case`
    if let Ok(mut case_ref) = source.extract::<PyRefMut<'_, PyCase>>() {
        case_ref.save(out_path, name, coord_crs)?;
        if let Some(sp) = state_path
            && let Some(st) = &case_ref.initial_state
        {
            st.save(sp).map_err(PyIOError::new_err)?;
        }
        return case_ref.summary(py);
    }

    let opts = build_export_options(
        preset,
        import_q_limits,
        lift_gsu,
        drop_oos,
        strip_cached_patches,
        sanitize_negative_i0,
        name,
        coord_crs,
    )?;

    // Case B: File path string (`*.raw` PSS/E, `*.json` pandapower JSON, `*.zip` pandapower CSV-ZIP)
    let (mut world, report) = if let Ok(path_str) = source.extract::<String>() {
        let p = Path::new(&path_str);
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        match ext.as_str() {
            "raw" => {
                build_v2_case_world_from_psse_raw(p, &opts).map_err(PyRuntimeError::new_err)?
            }
            "json" => {
                let net = load_pandapower_json(&path_str);
                build_v2_case_world_from_pandapower(&net, &opts).map_err(PyRuntimeError::new_err)?
            }
            "zip" => {
                let net = load_csv_zip(&path_str)
                    .map_err(|e| PyIOError::new_err(format!("load_csv_zip failed: {e}")))?;
                build_v2_case_world_from_pandapower(&net, &opts).map_err(PyRuntimeError::new_err)?
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported source file extension '.{other}' (expected .raw, .json, or .zip)"
                )));
            }
        }
    } else {
        // Case C: `rustpower.Network` or Python `pandapower` network object
        let net = extract_pandapower_network(&source)?;
        build_v2_case_world_from_pandapower(&net, &opts).map_err(PyRuntimeError::new_err)?
    };

    save_v2_case_with_options(&mut world, out_path, &opts).map_err(PyIOError::new_err)?;
    if let Some(sp) = state_path
        && !report.initial_state.bus_voltages.is_empty()
    {
        report.initial_state.save(sp).map_err(PyIOError::new_err)?;
    }

    let mut case = PyCase {
        world,
        initial_state: if report.initial_state.bus_voltages.is_empty() {
            None
        } else {
            Some(report.initial_state)
        },
        export_opts: opts,
    };
    case.summary(py)
}

pub fn register_v2_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let v2 = PyModule::new(py, "v2")?;
    v2.add_class::<PyCase>()?;
    v2.add_class::<PySimState>()?;
    v2.add_class::<PySimResult>()?;
    v2.add_class::<PySolver>()?;
    v2.add_function(wrap_pyfunction!(export_v2_case, &v2)?)?;
    parent.add_submodule(&v2)?;

    let sys = py.import("sys")?;
    let modules: Bound<'_, PyDict> = sys.getattr("modules")?.downcast_into()?;
    modules.set_item("rustpower.v2", &v2)?;

    // Also expose `export_v2_case` at root module level for one-line convenience
    parent.add_function(wrap_pyfunction!(export_v2_case, parent)?)?;
    Ok(())
}
