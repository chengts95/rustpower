# Changelog

## [0.6.2] - 2027-01-01

### Added

- **Generalized Finite-Element Power Flow (GFEM-PF) & Native v2 Modeling (`kron_ecs`)**
  - Add native 5-segment contiguous `HostGrid` and zero-allocation `GlobalAugmentedMatrixPlugin` direct-fill solver alongside Dual-Kron condensation (`SubstructurePolicy::DualKron | FlattenAll`).
  - Add self-contained device and substructure archetypes: first-class `PiBranch`, native 3-winding `Trafo3W` (supporting exact zero-impedance windings without auxiliary star buses), `GsuPlant`, `StarPlant`, `BusGeo`, and zero-DOF fixed-voltage Slack hosts (`n_state == 0`).
  - Add composable recursive subnetworks (`SubdomainHost`), same-parent-bus Channel-A parallel-tie collapse (`k_max = 0`), zero-Slack angle-droop islands, zero-rebuild live `N-1`/`N-2` islanding & reclosure, and `Tier 1` `FrozenExternalEquivalent` localized second-order subgrid equivalents.
  - Add `FrequencyDroop` active-power sharing on grid-forming (GFM) VSCs coupled to island-wide `DistributedSlack` (`rho`) with consistent terminal tangents (`w_eff = dP/drho`, `dQ/drho`) and decoupled `d`-axis actuation of lossy DC power bounds.
- **Nonsmooth Event-Bordered Continuation Power Flow (`kron_ecs::nonsmooth_cpf`)**
  - Rewrite GFEM nonsmooth CPF with in-place event-bordered Schur localization, single-device slope ratio `mu`, multi-device directional Schur-LCP, and exact `D`-level recursive subnetwork LIB penetration.
  - Make `EventMode::FastBounce` default with cubic Hermite SNB estimation (zero bisections) and gated spectral SVD diagnostics, plus post-switch smooth SNB detection when a `RegularSwitch` landing crosses a saddle-node bifurcation.
- **Cold-Start Robustness, Experimental N-1, v2 Archives & Python Module**
  - Add pure-matrix recursive DC cold-start (`dc_init`) with unambiguous phase-shift extraction (`150 deg` Yd5), slack-overflow loss balancing, signed susceptance, and 1-step linearized `Q-V` warmup.
  - Integrate single-loop Box-MCP Q-limits, RVC, base-adapted Delta-Schur warm start, and pluggable Global/Wavefront-Schur backends into experimental N-1 screening.
  - Add 3-tier `Case`/`State`/`Result` Aurora archive export with `[metadata]` schema/version/tier headers, pandapower `bus_geodata`/`geo` import (`BusGeo`), unified v2 export API, and the `rustpower.v2` Python module.

### Fixed

- Route Box-MCP `Lower <-> Upper` transitions through `Interior` and enforce a `>= 1.0` `gamma` floor after scaling, stabilizing cold-start Q-limited solves up to 70,000-bus systems (`ACTIVSg70k`, 0 KKT violations).
- Preserve branch and 2W/3W transformer thermal ratings (`RATEA/B/C`, `RATA1..3`) across PSS/E `.raw` import, `v1 -> v2` patch lifting, and subdomain tearing.
- Unify VSC `PccVoltage` onto linear-in-`lambda_q` complementarity and decouple lossy DC power limits to `d`-axis actuation to prevent Hessian singularities under `p_dc_min`.
- Fix `prepare_qlim` rejection when plant condensation empties the host active set (`#18`) and preserve pandapower JSON DataFrame indices, `sn_mva`, and `f_hz`.
- Detect smooth SNB crossings occurring during a `RegularSwitch` post-corner landing step in both `FastBounce` and `ExactEvents` modes across `Schur` and `NativeGlobal` backends.

## [0.6.1] - 2026-12-04

### Added

- **Levenberg-Marquardt Power Flow (`src/lm`) & Solver Backends**
  - Add full Levenberg-Marquardt power flow (`LMPF`) module supporting both exact and Gauss-Newton formulations, trust-region step control, and reusable prepared studies in Rust and Python (`rustpower.pyi`, `docs/python_api.md`).
  - Reuse `Ybus`-derived sparse analyses and private numerical workspaces across LMPF runs; report convergence status, residual norm, iteration count, voltages, and elapsed time without mutating the source grid.
  - Add pure-Rust `QDLDL` solver backend as the default for symmetric-indefinite LMPF augmented systems.
  - Adopt pure-Rust `Faer` LU as the default ordinary power-flow backend (removing the legacy `RSparse` backend) with native multi-RHS `resolve_multi` support.
  - Expose 64-bit `klu_l_tsolve` (`Solve::resolve_transpose`), multi-RHS solve interfaces, and optional wavefront-fused Schur hooks in `rustpower-sol-klu 0.1.6` while keeping `kron_ecs` backend-agnostic (`Faer` default or `KLU`).
- **Composable Dual-Channel ECS Dual-Kron Engine (`kron_ecs`)**
  - Add composable `KronHost` dual-channel engine (`PortStampTable` for zero-fill-in inward 1-port condensation and `BorderTable` for outward on-demand Schur borders), unified `GlobalAugmentedMatrixPlugin` backend, and `PreparedAugmented` / `AugmentedStudy` API (`AugmentedBackend::Global | Schur`) solving generator Q-limits and coordinated RVC in a single semismooth Newton loop without outer PV/PQ switching.
  - Add pluggable archetype and DER constraint plugins: `TerminalPlantPlugin`, `MeshedPvPlugin`, `PoiRvcStarPlugin`, `RemoteRvcPlugin`, `StoragePlugin` (inverter MVA circle, IEEE 1547 Volt-Var droop, SoC bounds), and composable multi-circle GFM/GFL `VscPlugin` (DC envelope, STATCOM clipping/recapture, slackless island stabilization, and configuration conflict validation).
  - Add recursive `VirtualPowerPlantMesh` / `VirtualPowerPlantPlugin` superelement subdomains supporting `b >= 1` AC tie-lines, cross-area voltage commands (`VppCyberCommand`), and 100%-localized active-power tie-line/interface transfer caps (`VppActiveInterchange`: total interface cap, per-line max-violation thermal cap, and fixed area interchange schedule with zero parent Schur ports for `b = 1`), plus live zero-rebuild updates via `VppCommandPipe`.
- **CPF Plugin Architecture, Python Bindings, I/O & Demos**
  - Add `(k+1) x (k+1)` constrained Q-limit/RVC CPF support via `KronCpfKernel` (`CpfBorderPlugin`) and `AugmentedStudy::run_cpf`.
  - Add PyO3 Python bindings and `.pyi` stubs for `prepare_qlim` / `AugmentedStudy` (with configurable `global`/`schur` backend and initialization modes), coordinated RVC, constrained `run_cpf`, `LMPF`, and N-1 follow-up / load-shedding workflows (`examples/python/n-1_and_cpf.ipynb`, `docs/N1_USAGE.md`).
  - Add native PSS/E v33 `.raw` importer (`src/io/psse`) and Arrow/Aurora archive registration for `VBusPu`, `Port4MatPatch`, and `RemoteVoltageGroups`.

### Changed

- Refactor `cpf` into an N-1-style `PreparedCpf` / `CpfStudy` plugin architecture with pluggable `CpfKernelRes`.
- Consolidate all augmented Q-limit, RVC, and constrained CPF solvers into `kron_ecs` (`src/qlim` now retains only shared configuration, report, and Box-MCP kernel types).
- Bump `rustpower-sol-klu` to `0.1.6` (with `rustpower-klu-sys 0.1.5`) to publish 64-bit `klu_l_tsolve` and wavefront Schur hooks.

### Deprecated

- Deprecate the legacy outer-loop PV/PQ switching plugin `QLimPlugin` (`basic::ecs::powerflow::qlim::QLimPlugin`). Use `kron_ecs::AugmentedStudy` (`prepare_augmented` / `PowerGrid.prepare_qlim`) instead for single-loop semismooth Newton Q-limits and coordinated RVC.

## [0.6.0] - 2026-11-14

### Added

- Add continuation power flow with tangent prediction, perpendicular correction, adaptive stepping, and explicit nose/termination results in Rust and Python.
- Add experimental fixed-partition N-1 studies with shared sparse analyses, bounded parallel workers, topology screening, detailed monitoring, and DCPF retries.
- Add optional Windows CUDA/cuDSS and hybrid N-1 execution with runtime probing and CPU fallback.
- Expose readable line/transformer identities for numerical events and islanded outages.
- Add a PEGASE 9241 Python demonstration covering ACPF, CPF, and N-1 workflows.

### Changed

- Add reusable second-right-hand-side solving for backends that support it, used by CPF correction.

### Implementation notes

- The overall design was completed by the author, Tianshi Cheng.
- GPT-6.1 implemented the CPU N-1 framework.
- Kimi 3.1 Pro implemented the CUDA N-1 backend and continuation power flow.

## [0.5.5]

### Fixed

- Allow legacy pandapower load tables to omit `const_i_percent` and `const_z_percent`; both fields default to `0.0`, preserving constant-power loads.

## [0.5.4] - 2026-10-15

### Fixed

- Fix the full CIGRE MV case with all switches present (#14).
- Support open switches on either winding of a two-winding transformer. Keep magnetizing current and core losses on the connected side.
- Apply transformer switch patches in `TransformerSwitchPlugin`, using Kron reduction. No extra buses are added.
- Keep original transformer IDs through loading and archives. Expose them as `trafo_id` in Python results.
- Fix Python builds after renaming `Readme.md` to `README.md`.

## [0.5.3]  

### Changed

- Python networks with switches need `switch_model="merge"` (Type A) or `"admittance"` (Type B). The grid remembers your choice. Unsupported switch types raise an error.
- Add optional `LineSwitchPlugin` for open line switches. Both Type A and Type B include it.
- Use Entity references for connections and cached `usize` indices for matrix access. Bus IDs stay separate from matrix indices.
- Store bus zones as strings in Rust and Python.
- Add `grid.validate()` to list invalid connections, including disabled elements. Run it when you want to check; saving stays unchanged. Reconnecting to a replacement bus after loading may be intentional.
- **Removal API change:** `remove()` queues a deletion. When the edit is committed, the bus is deleted and its connected elements are kept but marked out of service. Until then, nothing is deleted or disabled. Canceling the edit cancels both changes. Reconnect those elements before enabling them again.
- Use V4 Jacobian assembly with fewer lookup tables and searches.
- Enable Newton caching by default. Use `PowerGrid.clear_cache()` to clear it.
- **Rust API change:** `NewtonCache.j_pattern` now uses `JacobianCache`. Use `j_row_indices.len()` for the nonzero count.

### Fixed

- Fix pandapower bus IDs that have gaps or do not start at zero (#15). Keep the original IDs as `PPBusID`.
- Handle open line switches at either end. Keep charging at the connected end (#14).
- Accept text, numbers, and missing values in pandapower bus zones (#13).
- Fix bus-bus switch merging, finite switch impedance, and switch updates. Return results for every original bus.
- Reject invalid connections only for elements that are in service.
- Check network connections before replacing the current grid. A failed check keeps the old grid and its handles.
- Fix bus and branch state after grid replacement or archive loading. Fix DC solves with one unknown.
- Honor `qlim=True`. Combine generator Q limits at each bus, avoid counting clamped Q twice, and keep limited buses as PQ until `init_pf()`.
- Fix AC/DC cache updates and voltage starts. Q-limit retries keep the previous voltage; failed solves return failure without panicking.
- Fix stale results and voltage ordering in time-series runs.

### Experimental

- Add `experimental_fused_scalc` to calculate power and the Jacobian in one Ybus pass. Off by default.
- Add sparse matrix helpers and regression tests for bus IDs, switches, caches, Q limits, and AC/DC solves.

## [0.5.2] - Fix and Improvement 
- Fix many pandapower model processing bugs, now is accurate in most network cases.
- Add dcpf to solve some types of networks.
- Use standard 2-port network patch for branches.
- Refactor the postprocessing and remove obselete codes and structures.
- Add native newtonpf solver without ECS networks to further save memories.

## [0.5.1] - Fix and Improvement 
- Fix transformer model error caused by oversight in complex number division, still not same to pandapower's transformer handling but explainable.
- Fix python solver api docstring and add interface for iterations, tols, max_iter. 
- Avoid useless memory consumptions in python solver api, use numpy array in setup context.
- Further optimize the newton_pf and use norm Inf for tolerance check.
- Add an experimental jacobian cache api to store jacobian and Sbus workspace. 
- Suppress klu wrapper bindgen warnings and add search path to linux `/usr/lib`.
- New test scripts to benchmark other opensource pf libs.

## [0.5.0] - Pre-release
- Fix KLU wrapper small memory leak.
- Add intial python wrapper.
- Upgrade to Bevy 0.19.0.
- Upgrade bevy_archive to 0.4.0.
- **Newton-Raphson performance optimization**: Three variants benchmarked on PEGASE9241 (9241-bus):
  - **`fill_jacobian_ultimate`**: Directly fills the real-valued Jacobian matrix from `Ybus` + `V` + `Vnorm` + `Ibus` using a pre-computed sparsity pattern (`JacobianPattern`), bypassing the complex dS/dVm, dS/dVa CSC construction and slice/stack assembly entirely.
  - **Element-wise `dSbus_dV`**: Replaces the original 5× SpGEMM path with a single-pass O(nnz) traversal, avoiding expensive sparse matrix multiplications.
  - Combined, the optimized Newton-Raphson (`newton_pf`, using `fill_jacobian_ultimate`) achieves  **1.82×** on PEGASE9241.
  - **Benchmark results** (10 loops, PEGASE9241, release mode,intel 10700K):
    | Variant | rsparse | KLU |
    |---------|---------|-----|
    | no opt (original CSC path) | 216.92 ms | 184.72 ms |
    | half opt (element-wise dSbus_dV) | 175.50 ms (1.24×) | 139.11 ms (1.33×) |
    | opt (fill_jacobian_ultimate) | 152.34 ms (1.42×) | 119.19 ms (1.55×) |

## [0.4.1] - 2026-5-17
- Backport 0.5.0 new jacobian matrix formation, around 20-40% speed-up for a round of netwon iteration.
- Use bevy_archive 0.3.0 for archive case file.
  
## [0.4.0] - 2025-11-20
- Update to `bevy` 0.17.x. 
- Enable Arrow-based Parquet snapshot and binary file format (`bevy_archive` 0.2.x).

## [0.3.3] - 2025-9-19
- Fix solvers to reset symbolic lu factorizations after structure changes.

## [0.3.2] - 2025-7-31
- Remove the debug print in transformer module.

## [0.3.1] - 2025-6-27
- Allow asymmetrical transfomer `Ybus` injections.
- Temporal fix for `ecs_net` example.


## [0.3.0] - 2025-6-4
- Refactor power grid elements as ECS components and removed the legacy OOP `PFNetwork`.
- Refactor solvers and add `faer` solver as a new option.
- Modularized solver interfaces to allow flexible backend switching.
- Initial support for time-series simulations.
- Initial support for native ECS archive files.
  
## [0.2.0] - 2024-11-21
### Added
- **World’s First ECS-Based Power Flow Solver**:  
  Introduced the first-ever steady-state power system analysis program using the **Bevy ECS** architecture. This groundbreaking update shifts from the legacy `PFNetwork` to a modular, extensible design, paving the future way for advanced applications such as:
  - **Time-Series Simulations**
  - **Stochastic Power Flow**
  - **Optimal Power Flow**
  - **Custom Plugins for Domain-Specific Needs**  

  **Deprecation Notice**: The old `PFNetwork` is now deprecated. While it remains available as a demo for the Newton-Raphson power flow solver, it is no longer suitable for practical problem-solving. Users are encouraged to migrate to the ECS-based version for better scalability and flexibility.

- **Post-Processing Trait**:  
  Added a post-processing trait to demonstrate Rust's compositional design philosophy and how simulation results can be handled within the ECS framework, similar to working with dataframes. Users can implement their own post-processing methods, with provided examples serving as a starting point.

- **Switch Element Handling (Experimental)**:  
  Introduced experimental support for handling switch elements between buses, offering two optional methods:
  1. **Admittance-Based Method**: Models switches via admittance adjustments.
  2. **Node-Merging Method**: Simplifies switches by merging connected nodes.  
  These methods are implemented as optional plugins and are disabled by default.

### Fixed
- **Improved JSON Parsing for `pandapower`**:  
  Enhanced compatibility with `pandapower` networks, thanks to contributions from [@mancioshell](https://github.com/mancioshell).
- **Corrected Shunt Element Behavior**:  
  Shunt elements are now treated as admittances rather than PQ injections, ensuring consistency with `pandapower`’s implementation.

---

## [0.1.0] - 2024-05-10
### Added
- **Initial Project Release**:  
  - Established the foundational framework for Ybus and Sbus calculations.
  - Implemented the Newton-Raphson method for power flow analysis.
