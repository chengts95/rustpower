# RustPower
[![Crates.io](https://img.shields.io/crates/v/rustpower.svg)](https://crates.io/crates/rustpower)
[![Docs.rs](https://docs.rs/rustpower/badge.svg)](https://docs.rs/rustpower)
[![CI](https://github.com/chengts95/rustpower/actions/workflows/rust.yml/badge.svg)](https://github.com/chengts95/rustpower/actions)
RustPower is an ECS-based power flow calculation library designed primarily for native Rust applications and high-performance steady-state analysis of electrical power systems. Its Python bindings provide a transactional grid API and a numerical solver interface for seamless replacement of the Newton-Raphson solver using pandapower's `ppc`/`ppci` matrices and vectors.

## **Key Features**
- **High-Performance Newton-Raphson Engine**: Optimized single-pass $O(\text{nnz})$ `dSbus_dV` evaluation and branch-free symbolic Jacobian filling (`fill_jacobian_ultimate`).
- **DCPF Solver & Warm-Start Initialization**: Built-in DC power flow calculation and DCPF-initialized Newton-Raphson for accelerated convergence on stressed networks.
- **Iwamoto Optimal Multiplier**: Robust nonlinear solver using optimal deceleration step size $\mu$ to ensure convergence on ill-conditioned or heavily-loaded grids.
- **Continuation Power Flow (CPF)**: Trace unconstrained or Box-MCP Q-limited / RVC-regulated PV curves (`run_cpf`, `run_cpf_qlim`, `QlimStudy.run_cpf`) with SNB/LIB bifurcation classification and lower-branch tracing in Rust or Python, without optional features.
- **Single-Loop Box-MCP Q-Limits & Coordinated RVC (`kron_ecs` / `prepare_qlim`)**: Enforce generator reactive-power limits and multi-generator remote voltage control in a single semismooth Newton loop without outer PV/PQ switching, backed by selectable `global` and `schur` sparse engines.
- **Levenberg-Marquardt Power Flow (`LMPF`)**: Exact and Gauss-Newton trust-region solver with reusable prepared studies (`prepare_lmpf`) and pure-Rust `QDLDL` / `RSLAB` LDLᵀ backends for stressed networks.
- **Standard 2-Port Branch Modeling**: Rigorous $\Pi$-equivalent model for lines and transformers with complex tap ratios and phase shifts.
- **Stateful Jacobian & Solver Caching (`NewtonCache`)**: Reuses symbolic LU factorization and sparsity patterns across consecutive iterations.
- **Modular ECS & Composable Dual-Kron Architecture**: Built on Bevy ECS with composable `kron_ecs` DER and subdomain plugins (`TerminalPlantPlugin`, `MeshedPvPlugin`, `PoiRvcStarPlugin`, `RemoteRvcPlugin`, `StoragePlugin`, multi-circle GFM/GFL `VscPlugin`, and recursive `VirtualPowerPlantMesh` with localized tie-line/interface transfer caps).
- **Seamless Pandapower Solver Integration**: Use the Python `NewtonSolver` interface to replace the numerical Newton-Raphson solve using matrices and vectors prepared by pandapower through `ppc`/`ppci`. Pandapower retains model preparation and the surrounding workflow.
- **Zero-Copy NumPy Interface & Zero-Allocation Result Extraction**: The Python interface accesses contiguous `complex128` input buffers directly and writes results into pre-allocated NumPy output arrays with `extract_results()`, avoiding intermediate array copies at this interface. The solver still allocates and owns its internal matrices, vectors, and workspaces.
- **Basic Network Data Conversion**: Import supported basic elements from live pandapower networks, CSV-ZIP files, JSON, and PSS/E v33 `.raw` files into RustPower's native ECS model.
- **Multiple High-Performance Solvers**: Pure-Rust `RSLAB` (default LU & LDLᵀ) and `QDLDL` (default LMPF), plus optional `Faer` and `SuiteSparse KLU` backends.
- **Apache Arrow & Parquet Archiving**: High-performance state persistence powered by `bevy_archive 0.5.0`.

### Pandapower Integration Scope

The Python solver interface and the network importer serve different purposes. `NewtonSolver` operates on externally prepared numerical data, allowing pandapower workflows to use RustPower for the numerical solve. See the [solver integration report](docs/pandapower_integration_report.md) for this interface and its benchmarks.

Rust array indexing and this solver's sparse matrix indices use `usize`, a pointer-sized unsigned integer (64 bits on 64-bit platforms). NumPy/SciPy commonly supply signed `int32` or `int64` indices, so setup converts those index arrays into owned `usize` buffers. The zero-copy interface claim applies to compatible numerical buffers, not these integer index arrays.

For repeated solves, reuse the solver context and NumPy output arrays. `extract_results()` provides direct, zero-allocation output into caller-owned buffers after a solve, including voltages and cached power injections. These claims describe array access and result extraction at the Python interface, not an allocation-free solver. Context setup converts and copies data into solver-owned storage, and internal workspaces are allocated as needed.

`PowerGrid.from_pandapower()` converts supported basic network elements into RustPower's own ECS model. Its AC power-flow results have been validated against pandapower on selected IEEE benchmark systems. This conversion does not provide full compatibility with every pandapower element model, parameter, option, controller, or analysis feature. Networks with switches require an explicit `switch_model="merge"` (Type A) or `"admittance"` (Type B); no model is chosen automatically. RustPower's primary focus is native Rust modeling and simulation; see the [Python API guide](docs/python_api.md#pandapower-integration-scope) for the distinction and current switch limitations.

### **Jacobian Assembly**

Conventional slicing and reassembly versus single-pass direct sparse filling:

![Conventional Jacobian slicing and reassembly compared with direct sparse filling](docs/images/block-sparse-prefix-ordering.gif)

With the sparse structure prepared once, RustPower writes numerical values directly into the final compressed sparse column (CSC) Jacobian. The animation is schematic, not a timing comparison; independent columns are shown filling concurrently, while the current implementation is serial.

---

## **Performance Comparison**

RustPower is a power flow calculation library implemented in Rust. Below is a comparison between established standards and RustPower on the hot loop (caches Ybus and solver data for an invariant topology).

### **Core Solve Time (Newton-Raphson, Hot Loop)**
 
* Tested on Intel i7-10700K@4.7GHz with 32GB DDR4-3000 under Windows 11 with identical iteration counts at flat start initial condition:
  
| Case | Pandapower 3.5.4 (PyPI, Numba) | LightSim2Grid 1.0.0 (PyPI, KLU) | RustPower 0.5.2 (Python, KLU) | **RustPower (Rust Native, KLU)** |
| --- | --- | --- | --- | --- |
| **IEEE 39** | 15.1 ms | 0.035 ms | 0.044 ms | **0.023 ms** |
| **IEEE 118** | 17.1 ms | 0.095 ms | 0.080 ms | **0.059 ms** |
| **PEGASE 9241** | 244.1 ms | 22.9 ms | 21.0 ms | **20.0 ms** |

* On Intel Core Ultra 7 288V@5.1GHz, 32GB LPDDR5X-8533 under CachyOS / Linux 7.x:
  
| Case | Pandapower 3.5.4 (PyPI, Numba) | LightSim2Grid 1.0.0 (PyPI, KLU) | RustPower 0.5.2 (Python, KLU) | **RustPower (Rust Native, KLU)** |
| --- | --- | --- | --- | --- |
| **IEEE 39** | 4.36 ms | 0.017 ms | 0.021 ms | **0.014 ms** |
| **IEEE 118** | 5.18 ms | 0.051 ms | 0.040 ms | **0.031 ms** | 
| **PEGASE 9241** | 147.19 ms | 13.67 ms | 11.53 ms | **11.36 ms** |

*Note: Python columns reflect end-to-end execution within the Python runtime using official package builds.*

RustPower achieves native C++-grade performance with sub-millisecond execution on IEEE benchmark grids, scaling to solve the 9241-bus PEGASE system in just 11.3 ms on a modern laptop.

### **Key Advantages**

* **Low Memory Footprint**: For the 9,241-bus PEGASE system, RustPower peaks at only ~34 MB of RAM (a **15× reduction** compared to the 500+ MB footprint of pandapower frameworks). This allows thousands of parallel grid simulations (e.g., N-1 screening, Monte Carlo, RL environments) to run concurrently on standard hardware or resource-constrained cloud containers without thrashing memory bandwidth.
* **Memory Safety & Zero Allocation**: Leveraging Rust's compile-time ownership guarantees, RustPower eliminates segmentation faults, data races, and memory leaks by design. Combined with our ECS architecture, the core power flow iteration loop operates with zero heap allocations.
* **Seamless Numerical Solver Replacement & Direct Array I/O**: The Python `NewtonSolver` interface lets existing pandapower workflows replace the numerical Newton-Raphson stage using `ppc`/`ppci` data while retaining pandapower's model conversion and workflow control. Zero-copy access to compatible NumPy buffers and zero-allocation extraction into pre-allocated arrays avoid intermediate array creation in the result transfer path. Importing a network into RustPower's ECS model is a separate path with a defined subset of supported elements and parameters.

---

### **Plugin-Based Architecture**
RustPower leverages the **Bevy Plugin System**, allowing users to extend the solver with custom logic without modifying the core:
- **`BasePFPlugin`**: Core power flow pipeline (structure init, matrix builder, Newton-Raphson).
- **`DcpfNewtonPfPlugin`**: Solves DC power flow to initialize bus voltage angles prior to AC power flow.
- **`IwamotoPlugin`**: Implements Iwamoto's optimal step-size multiplier method for robust convergence under extreme load conditions.
- **`QLimPlugin` (Deprecated)**: Legacy outer-loop PV/PQ switching plugin. Prefer `kron_ecs::AugmentedStudy` (`prepare_augmented` in Rust, `grid.prepare_qlim()` in Python) for single-loop semismooth Newton Q-limits and coordinated RVC.
- **`SwitchPluginTypeA` / `SwitchPluginTypeB`**: Optional bus-bus switch modeling (exact node merging or admittance approximation). Both include **`LineSwitchPlugin`** and **`TransformerSwitchPlugin`** for line and two-winding transformer terminal switching. Each terminal plugin can also be used independently.
- **`TimeSeriesDefaultPlugins`**: Quasi-static time-series simulations with scheduled events.
- **`ArchivePlugin`**: High-performance ECS state persistence system.

### **High-Performance Data Archiving**
RustPower features a unique **Archive System** (based on `bevy_archive 0.5.0`):
- **Custom Arrow & Parquet Integration**: Columnar snapshot storage for high-performance time-series data and grid state persistence.
- **Multi-Format Persistence**: Save and restore full network state into Apache Parquet (`.parquet` / `.zip`), TOML, or CSV.

---

## **Installation**

### Rust Crate
Add RustPower to your `Cargo.toml`:

```toml
[dependencies]
rustpower = "0.6.0"
```

Available features:
- `rslab` (default): Pure-Rust RSLAB auto/LU backend for ordinary power flow and LDLᵀ backend for augmented systems, including `prepare_lmpf(backend="rslab-ldlt")` in Python.
- `qdldl` (default): Pure-Rust QDLDL backend for symmetric-indefinite LMPF augmented systems.
- `arrow` (default): Apache Arrow and Parquet snapshot support via `bevy_archive`.
- `faer`: High-performance portable linear algebra solver.
- `klu`: SuiteSparse KLU direct sparse solver (statically or dynamically linked).
- `python`: Python C-extension module bindings (PyO3).
- `experimental_n1`: Fixed-partition N-1 screening with shared analysis and parallel CPU workers.
- `experimental_n1_cuda`: Experimental Windows CUDA/cuDSS N-1 executor with runtime loading and CPU fallback. Ordinary Cargo builds remain CPU-only.

### Python Package
```bash
pip install rustpower
```

Windows wheels include the small CUDA bridge. To enable the experimental GPU N-1 backend, install the optional NVIDIA runtime packages (no CUDA Toolkit installation is required at runtime):

```bash
pip install "rustpower[cuda]"
```

Without those packages or a compatible GPU, `backend="auto"` uses the CPU. See the [CUDA N-1 guide](docs/n1_cuda.md) for backend selection, current limitations, and native builds.

---

## **Usage Examples**

### **Python API**

```python
import rustpower as rp
import pandapower.networks as nw

# 1. Load network from pandapower or a CSV-ZIP case file
net = nw.case118()
grid = rp.PowerGrid.from_pandapower(net)
# Or: grid = rp.PowerGrid("cases/IEEE118/data.zip")

# 2. Configure solver options (optional)
grid.enable_cache(True)       # Already enabled by default; reuses symbolic caches
grid.enable_dcpf_init(True)   # Enable DCPF angle initialization for faster convergence
# grid.enable_iwamoto(True)   # Use Iwamoto optimal multiplier for ill-conditioned cases

# 3. Solve power flow
report = grid.solve(tol=1e-8, max_iter=20)

if report.converged:
    print(f"Converged in {report.iterations} iterations, time: {report.runtime_ms:.2f} ms")
    print(grid.res_bus.head())
    print(grid.res_line.head())
    print(grid.res_trafo.head())

# 4. Fast parameter updates (warm-start incremental path)
load = grid.load(bus=10)
if load:
    load.p_mw = 100.0
grid.solve()  # Runs incremental solve reusing cached matrix topology

# 5. Transactional topology editing
with grid.edit() as e:
    new_bus_id, _ = e.add_bus(vn_kv=110.0, name="Substation_C")
    e.add_line(from_bus=10, to_bus=new_bus_id, length_km=15.0)
    e.add_load(bus=new_bus_id, p_mw=25.0, q_mvar=5.0)
grid.solve()  # Automatically triggers topology rebuild
```

### **Rust ECS Examples**

#### Basic Power Flow
Run the complete [`ecs_net`](examples/ecs_net.rs) example with: `cargo run --example ecs_net`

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
    println!("Converged in {} iterations", results.iterations);

    pf_net.post_process();
    pf_net.print_res_bus();
}
```

For DCPF initialization and Iwamoto optimal-multiplier solves, enable the corresponding plugins listed above. N-1 screening has dedicated runnable examples and commands in the [N-1 usage guide](docs/N1_USAGE.md#two-rust-examples).

Additional examples available in the `examples/` directory:
- [`archive_example.rs`](examples/archive_example.rs): TOML-based state restoration.
- [`arrow_archive_example.rs`](examples/arrow_archive_example.rs): Apache Arrow / Parquet snapshot serialization.

## **License**

This project is licensed under the MPLv2 License. See the [LICENSE](LICENSE) file for more details.

---

## **Contributions**

Contributions are welcome! Feel free to open an issue or submit a pull request to help improve the library.

---

## **Authors**
- Tianshi Cheng

---

## **Acknowledgements**

This project draws inspiration from:
- [Pandapower](https://github.com/e2nIEE/pandapower)
- [PyPower](https://github.com/rwl/PYPOWER)
- [MatPower](https://matpower.org)

Special thanks to:  
[T. Cheng, T. Duan, and V. Dinavahi, "ECS-Grid: Data-Oriented Real-Time Simulation Platform for Cyber-Physical Power Systems," IEEE Transactions on Industrial Informatics, vol. 19, no. 11, pp. 11128-11138, 2023.](https://era.library.ualberta.ca/items/5e45c2ff-9b92-41c7-b685-020110b77239)

Although ECS-Grid is a more complex electromagnetic transient (EMT) simulation system, its design philosophy and methodologies greatly influenced the development of this steady-state power flow solver.

## Single-Loop Box-MCP Q-Limits, RVC & Constrained CPF

RustPower 0.6.1 introduces the composable `kron_ecs` dual-channel engine (`PreparedAugmented` / `AugmentedStudy` in Rust, `PowerGrid.prepare_qlim()` and `PowerGrid.run_cpf_qlim()` in Python). Generator reactive-power limits and coordinated multi-generator remote voltage control (RVC) are solved in a single semismooth Newton loop without outer PV/PQ switching, with selectable `global` (default) and `schur` sparse backends that work out of the box on pure-Rust `RSLAB` as well as `KLU`/`Faer`. In Rust, `kron_ecs` further supports composable DER and superelement plugins (`StoragePlugin`, multi-circle GFM/GFL `VscPlugin`, and recursive `VirtualPowerPlantMesh` with 100%-localized tie-line/interface transfer caps). See the [Python Box-MCP QLim & CPF guide](docs/python_api.md#single-loop-box-mcp-q-limits--coordinated-rvc).

## Levenberg-Marquardt Power Flow

RustPower 0.6.1 adds exact and Gauss-Newton Levenberg-Marquardt power flow through reusable prepared studies. `prepare_lmpf()` captures a fixed-topology model and its augmented sparse structure; `run()` applies independent convergence and damping settings and returns residual and voltage results without modifying the source grid. The default LMPF backend is the pure-Rust QDLDL solver. See the [Python LMPF guide](docs/python_api.md#levenberg-marquardt-power-flow).

## Continuation Power Flow

RustPower 0.6.0 includes continuation power flow in the standard Rust and Python APIs without an optional feature or additional dependency. It uses tangent prediction and perpendicular correction, reuses the fixed V4 Jacobian structure, and follows accepted AC solutions along the PV curve. Reports distinguish a detected nose from termination before a nose is confirmed. See the [Python CPF guide](docs/python_api.md#continuation-power-flow) and the [PEGASE 9241 demo](examples/python/n-1_and_cpf.ipynb).

## Experimental N−1 contingency studies

The `experimental_n1` feature provides fixed-partition contingency screening with reusable prepared baselines. Single-branch outages are applied as fixed-size CSC value patches, preserving sparsity patterns and shared KLU symbolic analyses. Bridge analysis rejects newly formed slackless islands before numerical dispatch. Bounded task/result queues connect private numerical workers to a collector, with status-only or detailed reporting and DCPF retries for numerical failures. See the [Rust and Python usage guide](docs/N1_USAGE.md) and [parallel execution design](docs/design/n1_parallel_execution.md).

The optional Windows CUDA backend implements FP64 batched Newton execution with cuDSS sparse linear solves. It dynamically loads the native bridge, supports CPU fallback and hybrid CPU/GPU scheduling, and includes PTX for forward-compatible driver JIT on supported devices. CUDA and hybrid execution currently use base-AC initialization and device 0. See the [CUDA N-1 guide](docs/n1_cuda.md).

### Implementation credits

The overall design was completed by the author, Tianshi Cheng. GPT-6.1 implemented the CPU N-1 framework. Kimi 3.1 Pro implemented the CUDA N-1 backend and continuation power flow.
