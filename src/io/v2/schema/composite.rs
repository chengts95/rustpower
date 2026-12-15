//! Native RustPower v2 Recursive Composite / Multi-Subdomain Manifest schema.

use serde::{Deserialize, Serialize};

use crate::basic::ecs::elements::PiBranch;
use crate::kron_ecs::CrossAreaQControlCase;

use super::V2CaseFile;

fn default_true() -> bool {
    true
}

/// Physical AC tie-line connecting `parent_bus` to `child_bus`, carrying its initial switch state.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct TieBranchFileRecord {
    pub id: u64,
    pub parent_bus: i64,
    pub child_bus: i64,
    #[serde(default = "default_true")]
    pub in_service: bool,
    pub branch: PiBranch,
}

/// Attachment of one recursive child [`V2CompositeFile`] onto its parent via pure data tables.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2SubgridAttachmentFile {
    pub subgrid: V2CompositeFile,
    #[serde(default)]
    pub tie_branches: Vec<TieBranchFileRecord>,
    #[serde(default)]
    pub cross_q_controls: Vec<CrossAreaQControlCase>,
}

/// Solver-agnostic hierarchical RustPower v2 grid tree (zero `ChildOf`, zero `Y_bus`, zero `perm`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2CompositeFile {
    pub id: u64,
    pub grid: V2CaseFile,
    #[serde(default)]
    pub subgrids: Vec<V2SubgridAttachmentFile>,
}
