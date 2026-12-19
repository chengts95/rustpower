//! Consolidated SimBench 2034 Native RustPower v2 Benchmark Suite:
//! - `mv_semiurb`: 120-bus `1-MV-semiurb--2-no_sw` (96-step QSTS, hub decoupling, On-Demand Schur, GFM).
//! - `hvmv_1750`: 1,750-bus `1-HVMV-mixed-all-2-no_sw` (Aurora `.toml` + Arrow `.zip`, 1+15 `k_max=0`,
//!   $N-1$/$N-2$, Tier 1 Frozen-Schur, and pure-matrix recursive DCPF cold-start from `1.0∠0°`).

mod common;
mod hvmv_1750;
mod mv_semiurb;
