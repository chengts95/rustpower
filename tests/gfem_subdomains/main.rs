//! Consolidated GFEM Multi-Subdomain & 0-Slack Integration Test Suite:
//! - `vpp_nesting`: Multi-subnet parallel VPP, 3-level recursion, and tie interchange stepping.
//! - `tearing_n1`: Symmetric 0-Slack tearing on IEEE 39/118, $N-1$/$N-2$ GFM islanding & blackout.
//! - `slackless_droop`: 0-Slack physical droop reference degeneration, pull-out collapse & sharing.
//! - `localized_tiers`: Tier 0 Dirichlet vs Tier 1 `FrozenExternalEquivalent` vs Tier 2 exact.

mod cpf_v2;
mod localized_tiers;
mod slackless_droop;
mod tearing_n1;
mod vpp_nesting;
