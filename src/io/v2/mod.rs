//! Modular Native RustPower v2 File Format & Importers (`io::v2`).
//!
//! Strictly isolated from solver internals (zero edits to `kron_ecs` / `basic`):
//! - [`schema`]: one focused POD schema module per concern (`bus`, `branch`, `device`, `composite`, `profile`);
//! - [`codec`]: pure JSON / TOML disk I/O;
//! - [`import`]: pure one-way adapters into ECS `World`, [`crate::kron_ecs::CompositeCase`], and
//!   [`crate::kron_ecs::SimState`].

pub mod codec;
pub mod import;
pub mod schema;

pub use codec::*;
pub use import::*;
pub use schema::*;
