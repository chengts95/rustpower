//! Python bindings for the RustPower simulation framework.
#![cfg(feature = "python")]
#![allow(dead_code)]
pub mod cpf;
pub mod grid;
pub mod handles;
pub mod lmpf;
#[cfg(feature = "experimental_n1")]
pub mod n1;
pub mod network;
pub mod qlim;
pub mod solver;
#[cfg(feature = "archive")]
pub mod v2;

use pyo3::prelude::*;

/// Get the version of the rustpower package.
#[pyfunction]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Get the list of enabled features in this build.
#[pyfunction]
pub fn features() -> Vec<&'static str> {
    let mut f = Vec::new();
    if cfg!(feature = "klu") {
        f.push("klu");
    }
    if cfg!(feature = "klu_dyn") {
        f.push("klu_dyn");
    }
    if cfg!(feature = "faer") {
        f.push("faer");
    }
    if cfg!(feature = "archive") {
        f.push("archive");
    }
    if cfg!(feature = "arrow") {
        f.push("arrow");
    }
    if cfg!(feature = "qdldl") {
        f.push("qdldl");
    }
    if cfg!(feature = "python") {
        f.push("python");
    }
    if cfg!(feature = "experimental_n1") {
        f.push("experimental_n1");
    }
    if cfg!(feature = "experimental_n1_cuda") {
        f.push("experimental_n1_cuda");
    }
    f
}

/// Return (available, diagnostic) without selecting a backend or raising on a
/// missing GPU. Setting RUSTPOWER_N1_DISABLE_CUDA exercises the CPU fallback.
#[pyfunction]
pub fn n1_cuda_status() -> (bool, String) {
    #[cfg(feature = "experimental_n1_cuda")]
    {
        match crate::n1::cuda::cuda_status() {
            Ok(()) => (true, "CUDA device 0 is available".into()),
            Err(error) => (false, error),
        }
    }
    #[cfg(not(feature = "experimental_n1_cuda"))]
    {
        (false, "CUDA N-1 is not included in this build".into())
    }
}

/// Load a pandapower network from a CSV-ZIP file.
#[pyfunction]
pub fn load_csv_zip(path: String) -> PyResult<crate::io::pandapower::Network> {
    crate::io::pandapower::load_csv_zip(&path)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(format!("{}", e)))
}

#[pymodule]
pub fn rustpower(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();

    // High-level API classes in root module
    m.add_class::<grid::PowerGrid>()?;
    m.add_class::<grid::GridEditor>()?;
    m.add_class::<grid::SolveReport>()?;
    m.add_class::<cpf::Report>()?;
    m.add_class::<cpf::Nose>()?;
    m.add_class::<lmpf::Study>()?;
    m.add_class::<lmpf::Report>()?;
    m.add_class::<qlim::Study>()?;
    m.add_class::<qlim::Report>()?;
    m.add_class::<qlim::PyCpfQlimReport>()?;
    m.add_class::<qlim::PyRemoteVoltageGroup>()?;
    m.add_class::<qlim::PyRemoteVoltageMember>()?;
    m.add_class::<qlim::PyRemoteGroupResult>()?;

    #[cfg(feature = "experimental_n1")]
    {
        m.add_class::<n1::Study>()?;
        m.add_class::<n1::Faults>()?;
        m.add_class::<n1::Report>()?;
    }

    // IO classes
    m.add_class::<crate::io::pandapower::Network>()?;
    m.add_class::<crate::io::pandapower::Bus>()?;
    m.add_class::<crate::io::pandapower::Line>()?;
    m.add_class::<crate::io::pandapower::Impedance>()?;
    m.add_class::<crate::io::pandapower::Transformer>()?;
    m.add_class::<crate::io::pandapower::Load>()?;
    m.add_class::<crate::io::pandapower::Gen>()?;
    m.add_class::<crate::io::pandapower::ExtGrid>()?;
    m.add_class::<crate::io::pandapower::Shunt>()?;
    m.add_class::<crate::io::pandapower::SGen>()?;
    m.add_class::<crate::io::pandapower::Switch>()?;

    // Elemental Handles in root module
    m.add_class::<handles::BusHandle>()?;
    m.add_class::<handles::LineHandle>()?;
    m.add_class::<handles::TrafoHandle>()?;
    m.add_class::<handles::LoadHandle>()?;
    m.add_class::<handles::GenHandle>()?;
    m.add_class::<handles::ExtGridHandle>()?;
    m.add_class::<handles::ShuntHandle>()?;
    m.add_class::<handles::SGenHandle>()?;
    m.add_class::<handles::SwitchHandle>()?;

    // Register Solver as a submodule
    let solver_module = PyModule::new(py, "solver")?;
    solver_module.add_class::<solver::NewtonSolver>()?;
    m.add_submodule(&solver_module)?;

    // Also export NewtonSolver directly in root module for convenience
    m.add_class::<solver::NewtonSolver>()?;

    // Register in sys.modules so 'import rustpower.solver' works
    let sys = py.import("sys")?;
    let modules: Bound<'_, pyo3::types::PyDict> = sys.getattr("modules")?.downcast_into()?;
    modules.set_item("rustpower.solver", &solver_module)?;

    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(features, m)?)?;
    m.add_function(wrap_pyfunction!(n1_cuda_status, m)?)?;
    m.add_function(wrap_pyfunction!(load_csv_zip, m)?)?;

    #[cfg(feature = "archive")]
    v2::register_v2_module(py, m)?;

    Ok(())
}
