//! Decoupled DC-grid & HVDC GFEM elements (`kron_ecs::hvdc`).
//!
//! Organizes DC networks and AC/DC converters under the same EMT-AVM decoupled GFEM philosophy:
//! - [`dc_grid`]: Pure resistive DC network (`G_dc * U - I = 0`) and universal [`DcPort`] terminal
//!   contract for standalone DC devices (DC Slack, Droop, Constant-Power, Constant-Current).
//! - [`lcc`]: Modernized GFEM + Box-MCP + Semismooth Newton LCC-HVDC solver supporting both
//!   [`LccReactiveModel::BpaCompatible`] (midpoint approximation) and
//!   [`LccReactiveModel::OverlapIntegrated`] (exact commutation-overlap integral) with shared
//!   solver core, angle-eliminated voltage bounds, continuous/discrete OLTC tap control, and
//!   exact consistent AC port tangents.
//! - [`plugin`]: [`HvdcPlugin`] / [`HvdcElement`] embedding decoupled HVDC networks into an AC
//!   [`crate::kron_ecs::KronHost`] via Channel A (`PortStampTable`) and Channel B (`BorderTable`)
//!   with zero DC buses added to the AC admittance matrix.

pub mod dc_grid;
pub mod lcc;
pub mod plugin;

#[cfg(test)]
mod tests;

pub use dc_grid::*;
pub use lcc::*;
pub use plugin::*;

/// Exact 3-argument median `mid(a, b, c)` assuming `a <= c` (e.g. `a = x - x_max`, `c = x - x_min`).
/// Returns `(median_value, branch)` with `0 => a`, `1 => b` (interior, preferred on exact ties), `2 => c`.
#[inline]
pub(crate) fn mid3(a: f64, b: f64, c: f64) -> (f64, u8) {
    if b < a {
        (a, 0)
    } else if b > c {
        (c, 2)
    } else {
        (b, 1)
    }
}
