//! Immutable FEM-style Dual-Kron mesh representation.
//!
//! Clean 2-tier FEM hierarchy (zero nested `Vec`s, flat cache-contiguous storage):
//! - [`HostMesh`]: transmission backbone `[PQ | PV | Slack]` with pure host-to-host `Y_host`
//!   and fixed CSC symbolic structure forever;
//! - [`PlantMesh`]: isolated 1-port power plant elements attached to unique host POI ports:
//!   - `units: Vec<PlantUnitSpec>` — flat contiguous array of internal generator + complete 2-port
//!     GSU `[y_gg, y_gs; y_sg, y_ss]` bars;
//!   - `ports: Vec<PlantPortSpec>` — one entry per host POI bus carrying attached plants (either
//!     terminal-controlled units, a 1-to-m unit `PoiRvc` star sharing scalar `lambda`, or both);
//!   - `host_to_port: Vec<u32>` — O(1) sparse index from host bus `perm` to `ports` (`u32::MAX` if none).
//! - Global multi-port borders: only meshed host PV hubs and genuine cross-grid RVC groups.

use std::ops::Range;
use std::time::Duration;

use bevy_ecs::prelude::{Entity, Resource};
use nalgebra::DVector;
use nalgebra_sparse::CscMatrix;
use num_complex::Complex64;

use crate::qlim::model::{
    BusQStatus, LocalPvSpec, PreparedRemoteGroup, QlimTimings, RemoteGroupResult,
};

/// Sentinel in `PlantMesh::host_to_port` indicating no condensed plant attaches to this host bus.
pub const NO_PORT: u32 = u32::MAX;

/// Control modality of one internal GSU-generator bar inside a [`PlantMesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UnitControlKind {
    /// Left-end terminal Box-MCP (`|V_g| = v_set_pu`, `Q_g in [q_min_pu, q_max_pu]`).
    TerminalQlim,
    /// Member of its parent port's coordinated POI-RVC star (`Q_g(lambda) = clip(q0 + alpha * lambda)`).
    PoiRvcMember {
        /// Normalized participation factor (`sum(alpha) == 1` across the star).
        alpha: f64,
        /// Interior reference reactive injection `q0` (p.u.).
        q0_pu: f64,
    },
}

/// Complete, self-contained internal unit bar (`internal bus g <-> complete 2-port GSU <-> host POI s`).
#[derive(Clone, Copy, Debug)]
pub struct PlantUnitSpec {
    pub orig_g: usize,
    pub orig_s: usize,
    pub host_perm_s: usize,
    pub y_gg: Complex64,
    pub y_gs: Complex64,
    pub y_sg: Complex64,
    pub y_ss: Complex64,
    pub p_spec_pu: f64,
    pub q_fixed_pu: f64,
    pub q_min_pu: f64,
    pub q_max_pu: f64,
    pub v_set_pu: f64,
    pub b_scale: f64,
    pub v_init: Complex64,
    pub kind: UnitControlKind,
}

impl PlantUnitSpec {
    /// Clamped reactive output at group scalar `lambda` (used by `PoiRvcMember`).
    #[inline]
    pub fn q_at_lambda(&self, lam: f64) -> f64 {
        match self.kind {
            UnitControlKind::PoiRvcMember { alpha, q0_pu } => {
                (q0_pu + alpha * lam).clamp(self.q_min_pu, self.q_max_pu)
            }
            UnitControlKind::TerminalQlim => self.q_min_pu,
        }
    }

    /// True if this `PoiRvcMember` is strictly inside `(q_min, q_max)` at `lambda`.
    #[inline]
    pub fn is_unsaturated(&self, lam: f64, eps: f64) -> bool {
        match self.kind {
            UnitControlKind::PoiRvcMember { alpha, q0_pu } => {
                let raw = q0_pu + alpha * lam;
                raw > self.q_min_pu + eps && raw < self.q_max_pu - eps
            }
            UnitControlKind::TerminalQlim => false,
        }
    }
}

/// Optional POI-level coordinated voltage controller on a [`PlantPortSpec`] (`1..m` star units).
#[derive(Clone, Copy, Debug)]
pub struct PoiRvcSpec {
    /// Original index in the user's RVC group slice (for report ordering).
    pub rvc_group_idx: usize,
    /// Target voltage magnitude setpoint at host POI bus `s` (p.u.).
    pub v_set_pu: f64,
    /// Minimum group scalar `lambda_min = min_i (q_min_i - q0_i) / alpha_i`.
    pub lambda_min: f64,
    /// Maximum group scalar `lambda_max = max_i (q_max_i - q0_i) / alpha_i`.
    pub lambda_max: f64,
    /// Natural susceptance scale at host POI bus `s` for Box-MCP `mid`.
    pub b_scale: f64,
}

/// One unique host POI bus carrying `>= 1` condensed 1-port plant units.
#[derive(Clone, Debug)]
pub struct PlantPortSpec {
    /// Permuted host bus index `s` in `0..host.n_host`.
    pub host_perm_s: usize,
    /// Original full-grid bus index of POI bus `s`.
    pub orig_s: usize,
    /// Contiguous slice range into `PlantMesh::units` for all units attached to this POI.
    pub unit_range: Range<usize>,
    /// Present if this POI bus is regulated by a 1-to-m unit `PoiRvc` star (making `s` a host PV bus).
    pub poi_rvc: Option<PoiRvcSpec>,
}

/// Flat, cache-contiguous container of all isolated 1-port plant subcircuits (Inward Kron).
#[derive(Clone, Default)]
pub struct PlantMesh {
    /// All condensed internal unit bars, grouped contiguously by `PlantPortSpec::unit_range`.
    pub units: Vec<PlantUnitSpec>,
    /// One port record per unique host bus carrying attached condensed units.
    pub ports: Vec<PlantPortSpec>,
    /// O(1) map `host_perm -> port_idx` (`NO_PORT` if no condensed unit attaches to `host_perm`).
    pub host_to_port: Vec<u32>,
}

impl PlantMesh {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.units.is_empty()
    }

    #[inline]
    pub fn port_index(&self, host_perm: usize) -> Option<usize> {
        let idx = self.host_to_port[host_perm];
        if idx == NO_PORT {
            None
        } else {
            Some(idx as usize)
        }
    }

    pub fn num_terminal_units(&self) -> usize {
        self.units
            .iter()
            .filter(|u| matches!(u.kind, UnitControlKind::TerminalQlim))
            .count()
    }

    pub fn num_poi_rvc_plants(&self) -> usize {
        self.ports.iter().filter(|p| p.poi_rvc.is_some()).count()
    }

    pub fn num_poi_rvc_units(&self) -> usize {
        self.units
            .iter()
            .filter(|u| matches!(u.kind, UnitControlKind::PoiRvcMember { .. }))
            .count()
    }
}

/// Pure transmission backbone mesh (`[PQ | PV | Slack]`), with invariant CSC sparsity pattern.
#[derive(Clone)]
pub struct HostMesh {
    pub y_host: CscMatrix<Complex64>,
    pub mirror: Vec<usize>,
    pub s_host: DVector<Complex64>,
    pub v_init: DVector<Complex64>,
    pub npq: usize,
    pub npv: usize,
    pub host_perm_to_full: Vec<usize>,
    pub full_to_host_perm: Vec<usize>,
    pub q_fixed_host: Vec<f64>,
}

impl HostMesh {
    #[inline]
    pub fn n_host(&self) -> usize {
        self.y_host.ncols()
    }

    #[inline]
    pub fn n_active(&self) -> usize {
        self.npq + self.npv
    }

    #[inline]
    pub fn n_state(&self) -> usize {
        self.npv + 2 * self.npq
    }
}

/// Role of each host PV bus (`perm in npq..npq+npv`) in the global border model.
#[derive(Clone, Copy, Debug)]
pub(crate) enum HostPvRole {
    /// Genuine meshed host PV hub with local `Q_lim` bounds.
    MeshedLocal(LocalPvSpec),
    /// Host POI bus regulated by a condensed 1-to-m unit `PoiRvc` plant (`port_idx` in `PlantMesh::ports`).
    PoiRvcPort { port_idx: usize },
}

/// Complete immutable Dual-Kron FEM mesh resource owned by the isolated Kron SubApp.
#[derive(Clone, Resource)]
pub struct KronMesh {
    pub full_n_bus: usize,
    pub sbase: f64,
    pub bus_entities: Vec<Option<Entity>>,
    pub host: HostMesh,
    pub plants: PlantMesh,
    pub(crate) host_pv_roles: Vec<HostPvRole>,
    pub(crate) global_rvc: Vec<(usize, PreparedRemoteGroup)>,
    pub total_rvc_groups: usize,
}

impl KronMesh {
    pub fn num_terminal_plants(&self) -> usize {
        self.plants.num_terminal_units()
    }

    pub fn num_poi_rvc_plants(&self) -> usize {
        self.plants.num_poi_rvc_plants()
    }

    pub fn num_meshed_pv(&self) -> usize {
        self.host_pv_roles
            .iter()
            .filter(|r| matches!(r, HostPvRole::MeshedLocal(_)))
            .count()
    }

    pub fn num_global_rvc(&self) -> usize {
        self.global_rvc.len()
    }
}

/// Configuration options for the Dual-Kron solver.
#[derive(Clone, Copy, Debug)]
pub struct KronOptions {
    pub tol: f64,
    pub max_iter: usize,
    pub gamma_scale: f64,
    pub enable_local_qlim: bool,
    pub allow_pv_release: bool,
    pub qlim_activation_tol: f64,
    pub schur_damping: f64,
    pub use_fused_schur: bool,
    pub multi_rhs_strip_bytes: usize,
    pub enable_plant_condensation: bool,
}

impl Default for KronOptions {
    fn default() -> Self {
        Self {
            tol: 1e-8,
            max_iter: 50,
            gamma_scale: 1.0,
            enable_local_qlim: true,
            allow_pv_release: true,
            qlim_activation_tol: 0.5,
            schur_damping: 1e-10,
            use_fused_schur: true,
            multi_rhs_strip_bytes: 4 * 1024 * 1024,
            enable_plant_condensation: true,
        }
    }
}

impl KronOptions {
    #[inline]
    pub fn strip_width(&self, n_state: usize) -> usize {
        let col_bytes = (8 * n_state).max(1);
        (self.multi_rhs_strip_bytes / col_bytes).clamp(4, 64)
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.tol.is_finite() || self.tol <= 0.0 {
            return Err("KronOptions.tol must be finite and positive".into());
        }
        if self.max_iter == 0 {
            return Err("KronOptions.max_iter must be positive".into());
        }
        if !self.gamma_scale.is_finite() || self.gamma_scale <= 0.0 {
            return Err("KronOptions.gamma_scale must be finite and positive".into());
        }
        Ok(())
    }
}

/// Complete full-grid report returned by the Dual-Kron solver (1:1 comparable with `QlimReport`).
#[derive(Clone, Debug, Default, Resource)]
pub struct KronReport {
    pub converged: bool,
    pub iterations: usize,
    pub factorizations: usize,
    pub extra_resolves: usize,
    pub max_residual: f64,
    pub max_border_size: usize,
    pub host_n_bus: usize,
    pub condensed_terminal_plants: usize,
    pub condensed_poi_rvc_plants: usize,
    pub condensed_poi_rvc_units: usize,
    pub global_rvc_groups: usize,
    pub voltage: DVector<Complex64>,
    pub bus_status: Vec<BusQStatus>,
    pub bus_q_gen_mvar: Vec<f64>,
    pub remote_groups: Vec<RemoteGroupResult>,
    pub timings: QlimTimings,
    pub elapsed: Duration,
    pub error: Option<String>,
}
