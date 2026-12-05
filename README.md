# RustPower

[![Crates.io](https://img.shields.io/crates/v/rustpower.svg)](https://crates.io/crates/rustpower)
[![Docs.rs](https://docs.rs/rustpower/badge.svg)](https://docs.rs/rustpower)
[![CI](https://github.com/chengts95/rustpower/actions/workflows/rust.yml/badge.svg)](https://github.com/chengts95/rustpower/actions)
[![arXiv](https://img.shields.io/badge/arXiv-2611.39214-b31b1b.svg)](https://arxiv.org/abs/2611.39214)
[![DOI](https://zenodo.org/badge/github/799903178.svg)](https://doi.org/10.5281/zenodo.24871924)

A fast, modular power system simulation library in Rust with Python bindings—built on Bevy ECS and pure-Rust sparse solvers (`Faer`, `QDLDL`), with optional `KLU` and Windows `CUDA` acceleration.

## Beyond Legacy Solvers: Farewell to Outer-Loop PV/PQ Switching

Thanks to its flexible ECS architecture, RustPower unlocks modern numerical algorithms that traditional monolithic power-flow software struggles to adopt. Using a single-loop [**semismooth Newton / Box-MCP**](https://arxiv.org/abs/2611.39214) formulation, it delivers uniquely reliable generator Q-limits, coordinated remote voltage control (RVC), and full-branch continuation power flow (CPF)—replacing decades-old outer PV/PQ switching loops, external voltage-control heuristics, and fragile limit-induced CPF restarts with one unified Newton framework.

![Unified Box-MCP Continuation Power Flow on IEEE 118 with Local Q-Limits and Coordinated RVC](docs/images/cpf-box-mcp-rvc.gif)

*IEEE 118 traced in one Newton loop (`run_cpf_qlim`): coordinated RVC holds Bus 43 at `1.000 p.u.` until `Qmax` saturation (`λ = 1.618`), crosses the limit-induced nose (`λ = 2.092`, 31 buses clamped), and traces the lower branch down to `λ = 0.090`—releasing `Qmax` clamps, activating `Qmin`, and re-locking Bus 43 back to `1.000 p.u.`.*

---

## Why RustPower?

| | Traditional Outer-Loop Tools | **RustPower** |
| :--- | :--- | :--- |
| **Generator Q-Limits** | Outer PV→PQ switching loops that repeatedly rebuild partitions | **Single-loop bidirectional Box-MCP** with invariant symbolic LU |
| **Remote Voltage Control** | External controller or binary-search loops | **Solved jointly in the same Newton step** with live setpoint updates |
| **Continuation Power Flow** | Unconstrained, or stops at Q-limit corners | **Crosses SNB & LIB noses** and traces lower-branch clamp release |
| **Speed & Memory** | High memory overhead on large grids | **11.4 ms / ~34 MB** on 9,241 buses; **70k-bus QLim + 565 RVC in ~1.1 s** |
| **Installation** | Often tied to C/C++/SuiteSparse build chains | **Pure Rust by default** (`pip install rustpower`), optional `KLU` / `CUDA` |

---

## Key Features

- **Single-Loop Box-MCP Q-Limits & Coordinated RVC (`kron_ecs` / `prepare_qlim`)**: Enforce generator reactive-power limits and multi-generator remote voltage control in a single semismooth Newton loop without outer PV/PQ switching, using selectable `global` (default) or `schur` sparse backends.
- **High-Performance Newton-Raphson Core**: Single-pass $O(\text{nnz})$ `dSbus_dV` evaluation, pre-permuted branch-free symbolic Jacobian filling (`fill_jacobian_ultimate`), stateful `NewtonCache`, DCPF warm-start, and Iwamoto optimal multiplier.
- **Unified Continuation Power Flow (`CPF`)**: Trace unconstrained or Box-MCP Q-limited / RVC-regulated PV curves (`run_cpf`, `run_cpf_qlim`, `QlimStudy.run_cpf`) with SNB/LIB bifurcation classification, lower-branch tracing, and optional spectral diagnostics—no optional Cargo features required.
- **Levenberg-Marquardt Power Flow (`LMPF`)**: Exact and Gauss-Newton trust-region solver with reusable prepared studies (`prepare_lmpf`) and pure-Rust `QDLDL` backend for stressed or ill-conditioned networks.
- **Composable ECS & Superelement Subdomain Plugins (Rust `kron_ecs`)**: Plug in `TerminalPlantPlugin`, `MeshedPvPlugin`, `PoiRvcStarPlugin`, `RemoteRvcPlugin`, `StoragePlugin` (MVA circle, IEEE 1547 Volt-Var droop, SoC bounds), multi-circle GFM/GFL `VscPlugin`, and recursive `VirtualPowerPlantMesh` subdomains with 100%-localized tie-line/interface transfer caps.
- **Multiple Linear Solver Backends**: Pure-Rust `Faer` (default LU) and `QDLDL` (default LMPF), plus optional `SuiteSparse KLU` (used in official PyPI wheels) and experimental Windows `CUDA/cuDSS` (for N−1).
- **Pandapower & PSS/E Interoperability**: Drop-in `NewtonSolver` acceleration for pandapower `ppc`/`ppci` matrices (zero-copy NumPy input access and zero-allocation `extract_results()`), plus native ECS importers for pandapower networks, CSV-ZIP, JSON, PSS/E v33 `.raw`, and Apache Arrow/Parquet archives (`bevy_archive 0.5`).

---

## Direct Column-Wise Sparse Jacobian Assembly

![Conventional Jacobian slicing and reassembly compared with direct sparse filling](docs/images/block-sparse-prefix-ordering.gif)

With the sparse pattern prepared once, RustPower writes numerical values straight into the final compressed sparse column (CSC) Jacobian without intermediate slicing or reassembly. *(Schematic sequence; independent columns are shown concurrently while the current implementation is serial.)*

---

## Core Solvers & Study Workflows

### Single-Loop Box-MCP Q-Limits, RVC & `kron_ecs`

- **Python**: `grid.prepare_qlim(remote_groups=..., backend="global" | "schur", initialization="source" | "base-ac")` builds a reusable `QlimStudy` supporting `run()`, `run_cpf()`, live `set_remote_setpoint()` updates without symbolic rebuilds, and `apply()`. See the [Python Box-MCP & CPF guide](docs/python_api.md#single-loop-box-mcp-q-limits--coordinated-rvc).
- **Rust**: `kron_ecs::prepare_augmented` / `AugmentedStudy` exposes the same dual-backend engine (`AugmentedBackend::Global | Schur`), plus full `KronHost` composability for DERs (`StoragePlugin`, `VscPlugin`) and recursive `VirtualPowerPlantMesh` subdomains with localized active-power interchange caps (`VppActiveInterchange`).
- **Backends**: Works out of the box on pure-Rust `Faer` as well as `KLU`.

### Continuation Power Flow (CPF)

Available in both Rust (`crate::cpf`, `kron_ecs::KronCpfKernel`) and Python (`grid.run_cpf()`, `grid.run_cpf_qlim()`, `study.run_cpf()`) with no optional features required. Supports tangent prediction, perpendicular correction, explicit nose detection vs. early-stop termination, SNB/LIB classification, and lower-branch tracing. See the [Python CPF guide](docs/python_api.md#continuation-power-flow) and the [PEGASE 9241 notebook](examples/python/n-1_and_cpf.ipynb).

### Levenberg-Marquardt Power Flow (LMPF)

`prepare_lmpf()` captures a fixed-topology model and its augmented sparse structure for exact or Gauss-Newton trust-region solves without mutating the source grid. Uses pure-Rust `QDLDL` by default. See the [Python LMPF guide](docs/python_api.md#levenberg-marquardt-power-flow).

### Experimental N−1 Contingency Studies

Enable `experimental_n1` for fixed-partition N−1 screening with shared KLU symbolic analyses, CSC value patches, slackless-island bridge filtering, parallel CPU workers, and optional DCPF retries. On Windows, `experimental_n1_cuda` adds dynamically loaded FP64 batched cuDSS execution with automatic CPU fallback. See the [N−1 usage guide](docs/N1_USAGE.md), [parallel execution design](docs/design/n1_parallel_execution.md), and [CUDA N−1 guide](docs/n1_cuda.md).

### Pandapower Integration Scope

The Python solver interface and the network importer serve different purposes:
- **`NewtonSolver` (numerical replacement)**: Operates directly on externally prepared `ppc`/`ppci` matrices while pandapower retains modeling and workflow control. Contiguous `complex128` input buffers are accessed zero-copy and `extract_results()` writes into caller-owned NumPy buffers without intermediate copies; signed NumPy/SciPy index arrays (`int32`/`int64`) are converted to owned `usize` buffers during setup, and the solver owns its internal workspaces. See the [solver integration report](docs/pandapower_integration_report.md).
- **`PowerGrid.from_pandapower()` (ECS importer)**: Converts supported basic elements (buses, lines, two-winding transformers, loads, generators, external grids, shunts, static generators, and switches) into RustPower's native ECS model. Networks with switches require an explicit `switch_model="merge"` (Type A) or `"admittance"` (Type B). See the [Python API guide](docs/python_api.md#pandapower-integration-scope).

---

## Performance Comparison

Hot-loop Newton-Raphson solve time (cached `Ybus` and solver workspace on invariant topology, identical flat-start iteration counts):

* **Intel i7-10700K @ 4.7 GHz, 32 GB DDR4-3000, Windows 11:**

| Case | Pandapower 3.5.4 (PyPI, Numba) | LightSim2Grid 1.0.0 (PyPI, KLU) | RustPower 0.5.2 (Python, KLU) | **RustPower (Rust Native, KLU)** |
| --- | --- | --- | --- | --- |
| **IEEE 39** | 15.1 ms | 0.035 ms | 0.044 ms | **0.023 ms** |
| **IEEE 118** | 17.1 ms | 0.095 ms | 0.080 ms | **0.059 ms** |
| **PEGASE 9241** | 244.1 ms | 22.9 ms | 21.0 ms | **20.0 ms** |

* **Intel Core Ultra 7 288V @ 5.1 GHz, 32 GB LPDDR5X-8533, Linux 7.x:**

| Case | Pandapower 3.5.4 (PyPI, Numba) | LightSim2Grid 1.0.0 (PyPI, KLU) | RustPower 0.5.2 (Python, KLU) | **RustPower (Rust Native, KLU)** |
| --- | --- | --- | --- | --- |
| **IEEE 39** | 4.36 ms | 0.017 ms | 0.021 ms | **0.014 ms** |
| **IEEE 118** | 5.18 ms | 0.051 ms | 0.040 ms | **0.031 ms** |
| **PEGASE 9241** | 147.19 ms | 13.67 ms | 11.53 ms | **11.36 ms** |

*Python columns measure end-to-end execution within the Python runtime. On PEGASE 9241, RustPower peaks at ~34 MB RAM (~15× lower than pandapower), enabling high-concurrency screening, time-series, and RL workloads with zero hot-loop heap allocations.*

---

## Installation

### Rust Crate

```toml
[dependencies]
rustpower = "0.6.1"
```

Available Cargo features:
- `faer` *(default)*: Pure-Rust portable sparse LU backend for ordinary power flow, Box-MCP, and CPF.
- `qdldl` *(default)*: Pure-Rust QDLDL backend for symmetric-indefinite LMPF augmented systems.
- `arrow` *(default)*: Apache Arrow and Parquet snapshot persistence via `bevy_archive 0.5`.
- `klu` / `klu_dyn`: SuiteSparse KLU direct sparse solver (static or dynamic linking).
- `python`: PyO3 Python C-extension bindings.
- `experimental_n1`: Fixed-partition N−1 contingency screening with parallel CPU workers.
- `experimental_n1_cuda`: Experimental Windows CUDA/cuDSS N−1 executor with runtime loading and CPU fallback.

### Python Package

```bash
pip install rustpower
```

For the experimental Windows CUDA N−1 runtime (no CUDA Toolkit required):

```bash
pip install "rustpower[cuda]"
```

---

## Quick Start

### Python API (ACPF, Box-MCP Q-Limits/RVC & CPF)

```python
import pandapower.networks as nw
import rustpower as rp

# 1. Load from pandapower or CSV-ZIP and run standard ACPF
grid = rp.PowerGrid.from_pandapower(nw.case118())
report = grid.solve(tol=1e-8, max_iter=20)
print(f"ACPF converged={report.converged} in {report.iterations} iters ({report.runtime_ms:.2f} ms)")

# 2. Single-loop Box-MCP Q-limits + coordinated RVC (no outer PV/PQ loop)
qlim = grid.prepare_qlim(backend="global")
qrep = qlim.run(tol=1e-8)
print(f"Box-MCP QLim converged={qrep.converged} in {qrep.iterations} iters")

# 3. Unified Box-MCP Continuation Power Flow (SNB / LIB + lower branch)
cpf = qlim.run_cpf(tol=1e-6, step0=0.15, step_max=0.4, trace_lower_branch_points=10)
print(f"CPF passed_nose={cpf.passed_nose}, lambda_max={cpf.lambda_max:.4f}, bif={cpf.bifurcation_type}")
```

See the full [Python API Guide](docs/python_api.md) for transactional `grid.edit()`, `prepare_lmpf()`, `RemoteVoltageGroup`, `NewtonSolver`, and Arrow/Parquet archiving.

### Rust ECS Example

Run with `cargo run --release --example ecs_net`:

```rust
use std::env;
use rustpower::{io::pandapower::load_csv_zip, prelude::*};

fn main() {
    let dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let zipfile = format!("{}/cases/IEEE118/data.zip", dir);
    let net = load_csv_zip(&zipfile).unwrap();

    let mut pf_net = PowerGrid::default();
    pf_net.world_mut().insert_resource(PPNetwork(net));
    pf_net.init_pf_net();
    pf_net.run_pf();

    let results = pf_net.world().get_resource::<PowerFlowResult>().unwrap();
    assert!(results.converged);
    pf_net.post_process();
    pf_net.print_res_bus();
}
```

### Core ECS Plugins

- `BasePFPlugin`: Standard AC power-flow pipeline (initialization, CSC matrix builder, Newton-Raphson).
- `DcpfNewtonPfPlugin` / `IwamotoPlugin`: DC angle warm-start and Iwamoto optimal multiplier.
- `SwitchPluginTypeA` / `SwitchPluginTypeB` (including `LineSwitchPlugin` & `TransformerSwitchPlugin`): Bus-bus and branch terminal switch modeling.
- `TimeSeriesDefaultPlugins` / `ArchivePlugin`: Quasi-static time-series and Arrow/Parquet/TOML state persistence.
- `QLimPlugin` *(Deprecated)*: Legacy outer-loop PV/PQ switching plugin; use `kron_ecs::AugmentedStudy` (`prepare_augmented` / `grid.prepare_qlim()`) instead.

Additional runnable examples in `examples/`: [`ecs_net.rs`](examples/ecs_net.rs), [`archive_example.rs`](examples/archive_example.rs), [`arrow_archive_example.rs`](examples/arrow_archive_example.rs), [`pegase9241_ecs.rs`](examples/pegase9241_ecs.rs), [`time_series.rs`](examples/time_series.rs), [`n1_run.rs`](examples/n1_run.rs).

---

## Citation

If you use RustPower in your research, please cite the software archive (Zenodo Concept DOI—always resolves to the latest version) and/or the associated methodological paper:

```bibtex
@software{cheng_rustpower,
  author    = {Cheng, Tianshi},
  title     = {{RustPower}: A Fast, Modular Power System Simulation Library in {Rust}},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24871924},
  url       = {https://doi.org/10.5281/zenodo.24871924}
}

@article{cheng2026qlim,
  author  = {Cheng, Tianshi and Dinavahi, Venkata},
  title   = {Unified Formulation of Voltage Control Constraints for Conventional and Continuation Power Flow via Semismooth {Newton} and On-Demand {Schur} Reduction},
  journal = {arXiv preprint arXiv:2611.39214},
  year    = {2026},
  doi     = {10.48550/arXiv.2611.39214}
}
```

## License

Licensed under the [MPL-2.0 License](LICENSE). Contributions, issues, and pull requests are welcome.

## Authors & Implementation Credits

- **Author & Overall Design**: Tianshi Cheng
- **Implementation Credits**: GPT-6.1 implemented the CPU N−1 framework; Kimi 3.1 Pro implemented the CUDA N−1 backend and initial continuation power flow.

## Acknowledgements

Inspired by [Pandapower](https://github.com/e2nIEE/pandapower), [PyPower](https://github.com/rwl/PYPOWER), and [MATPOWER](https://matpower.org), and by the ECS simulation architecture of:

> T. Cheng, T. Duan, and V. Dinavahi, "ECS-Grid: Data-Oriented Real-Time Simulation Platform for Cyber-Physical Power Systems," *IEEE Transactions on Industrial Informatics*, vol. 19, no. 11, pp. 11128–11138, 2023.
