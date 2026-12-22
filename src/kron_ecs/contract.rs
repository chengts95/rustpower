//! Pure-matrix contract between ECS plugins / recursive [`VirtualPowerPlantMesh`]es
//! and the invariant-symbolic host linear solver.
//!
//! Design invariants:
//! - Zero Bevy `Changed<T>` change detection anywhere; all external actions flow through
//!   explicit deterministic command pipes (`HostCommandPipe`, or per-plugin command queues).
//! - Zero device/constraint enums in the core contract.
//! - The linear solver (`SolverUpdate`) sees strictly `HostGrid`, `HostState`,
//!   `PortStampTable` (Channel A: inward `b = 1` condensation), and `BorderTable`
//!   (Channel B: outward `k`-port on-demand Schur borders).

use std::ops::Range;
use std::time::Duration;

use bevy_ecs::prelude::*;
use bevy_ecs::schedule::ScheduleLabel;
use nalgebra_sparse::CscMatrix;
use num_complex::Complex64;

use crate::basic::jacobian_cache::JacobianCache;

/// Sentinel index for empty sparse lookup slots in [`PortStampTable`].
pub const NO_PORT_ENTRY: u32 = u32::MAX;

/// The single numerical index component carried by every active solver entity in the Constraint SubWorld.
///
/// Contiguous 5-segment global ordering (`usize` / 64-bit `u64`, zero casts):
/// - `0 .. npq`                          : Static PQ (`StaticNode`, 2 DOFs in `J_0`)
/// - `npq .. n_active`                   : Static PV (`StaticNode`, 1 DOF in `J_0`)
/// - `n_active .. n_static_buses`        : Static Slack (`StaticNode`, 0-DOF eliminated)
/// - `n_static_buses .. n_host`          : Dynamic Bus (`DynamicNode`, 2 DOFs in dynamic region)
/// - `n_host .. n_host + n_aux`          : External Augmented Entity (`DistributedSlack`, `CoordinatedRvc`, VSC `PccVoltage`, etc.)
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PermIdx(pub usize);

/// Schedule Phase 0 (explicit reset): plugins reset their runtime active sets & internal
/// states before a fresh solve without coupling `KronHost` to plugin types.
#[derive(ScheduleLabel, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SolverReset;

/// Schedule Phase (checkpoint save): plugins snapshot their own runtime state into plugin-local
/// resources without coupling `KronHost` or outer drivers (CPF, N-1, QSTS) to concrete plugin types.
#[derive(ScheduleLabel, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SolverSaveCheckpoint;

/// Schedule Phase (checkpoint rollback): plugins restore their own runtime state from the last
/// [`SolverSaveCheckpoint`].
#[derive(ScheduleLabel, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SolverRollback;

/// Schedule Phase (loading propagation): propagates `HostState::loading_alpha` into any nested
/// subdomain plugins without coupling `KronHost` or outer drivers to subdomain types.
#[derive(ScheduleLabel, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SolverSyncLoading;

/// Generic per-component checkpoint buffer installed by each plugin for its own runtime state.
#[derive(Resource)]
pub struct ComponentCheckpoint<T: Component + Clone>(pub Vec<(Entity, T)>);

pub fn save_component_checkpoint_system<T: Component + Clone>(
    q: Query<(Entity, &T)>,
    mut ckpt: ResMut<ComponentCheckpoint<T>>,
) {
    ckpt.0.clear();
    ckpt.0.extend(q.iter().map(|(e, c)| (e, c.clone())));
}

pub fn rollback_component_checkpoint_system<
    T: Component<Mutability = bevy_ecs::component::Mutable> + Clone,
>(
    ckpt: Res<ComponentCheckpoint<T>>,
    mut q: Query<&mut T>,
) {
    for &(ent, ref saved) in &ckpt.0 {
        if let Ok(mut dst) = q.get_mut(ent) {
            *dst = saved.clone();
        }
    }
}

/// Register a plugin-owned state component `T` into [`SolverSaveCheckpoint`] and [`SolverRollback`].
pub fn register_checkpoint_component<
    T: Component<Mutability = bevy_ecs::component::Mutable> + Clone,
>(
    app: &mut bevy_app::App,
) {
    if !app.world().contains_resource::<ComponentCheckpoint<T>>() {
        app.insert_resource(ComponentCheckpoint::<T>(Vec::new()));
        app.add_systems(SolverSaveCheckpoint, save_component_checkpoint_system::<T>);
        app.add_systems(SolverRollback, rollback_component_checkpoint_system::<T>);
    }
}

/// Schedule Phase 0b (pre-solve validation): pure ECS `Query` conflict & DOF gatekeepers
/// halt execution before the Newton loop starts by writing `HostState.last_error`.
#[derive(ScheduleLabel, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SolverValidate;

/// Ordered system sets within [`SolverValidate`] so plugins claim DOF ownership independently
/// with zero cross-plugin imports.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ValidateSet {
    /// Reset [`DofOwnershipTable`] and run local single-entity `Query` gatekeepers.
    LocalGates,
    /// Plugins independently claim per-bus DOF bits (`VA_ROW | VM_ROW | P_COL | Q_COL`).
    ClaimDofs,
    /// Verify global invariants (e.g., every synchronous island has at least one angle reference).
    Finalize,
}

/// Schedule Phase 0c (pre-solve matrix compilation): compiles ECS constraint entities in the
/// dedicated Constraint SubWorld directly into [`HostGrid`], [`MatrixWorkspace`], and
/// [`CustomBorderRegistry`] right before Newton begins.
#[derive(ScheduleLabel, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SolverCompile;

/// Ordered system sets within [`SolverCompile`].
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompileSet {
    /// Compile Constraint SubWorld entities + unpermuted `Y_bus` into `HostGrid` & `MatrixWorkspace`.
    BuildHostGrid,
    /// Begin a fresh staging pass on [`CustomBorderRegistry`].
    BeginBorders,
    /// Plugins independently push their own `CustomBorderReservation` entries.
    ReserveBorders,
    /// Diff staged reservations against previous frame and mark `dirty` only if changed.
    FinalizeBorders,
}

/// Schedule Phase 1: archetypes, constraint plugins, and nested VPP meshes read
/// `HostGrid` + `HostState` and emit pure numeric contributions into
/// [`PortStampTable`] and [`BorderTable`].
#[derive(ScheduleLabel, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SolverPre;

/// Ordered system sets within [`SolverPre`] so plugins communicate strictly through
/// [`PortStampTable`] and [`BorderTable`] without querying each other's components.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PreSet {
    /// Drain per-plugin explicit command pipes (zero `Changed<T>`).
    FlushPluginCommands,
    /// Constitutive element evaluation: pure `(Element, PowerPort, &mut PortStamp)` systems.
    EvalDevices,
    /// Channel A assembly (`port_assembly_system` + 1-port plant/VPP condensers -> `PortStampTable`).
    Condense1Port,
    /// Refresh `s_calc_total = s_calc_grid + PortStampTable.s_port` and Q-limit activation latch.
    ActivateQlim,
    /// Channel B VM-port allocation (`MeshedPv`, saturated `PoiRvcStar`) so `vm_border_of` is ready.
    RegisterVmBorders,
    /// Channel B sparse row/col emission (`MeshedPv`, saturated `PoiRvcStar`, `RemoteRvc`, `b>=2` VPP).
    EmitBorders,
    /// Global-Dynamic bus `(va, vm)` emission after cross-bus plugins record their coordination links.
    EmitDynamicBuses,
    /// Outer-framework border emission (`CpfBorderPlugin`) that reads all active borders `0..k`.
    EmitOuterBorders,
}

/// Schedule Phase 2: pure matrix solver — assembles `J_host` + `PortStampTable` stamps,
/// refactorizes KLU (invariant symbolic structure), and solves `BorderTable` via
/// Wavefront Schur to write `HostState::{dx_0, du}`.
#[derive(ScheduleLabel, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SolverUpdate;

/// Schedule Phase 3: host applies damped voltage updates, and archetypes / nested VPPs
/// read `HostState::{dx_0, du}` to execute internal recovery and Box-MCP updates.
#[derive(ScheduleLabel, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SolverPost;

/// Ordered system sets within [`SolverPost`] for unified global positivity-guarded damping.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PostSet {
    /// Outer frameworks (e.g. CPF) publish scalar increments such as `HostState.d_alpha`.
    ExtractOuterStep,
    /// Recover internal steps (e.g. `PoiRvcStar` `d_lambda`) and tighten `HostState.damping`.
    ComputeDamping,
    /// Apply `HostState.damping`-scaled updates to host voltages and all plugin internal states.
    ApplyUpdates,
}

/// Operating mode of the explicit top-level [`super::host::KronHost`] loop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SolveMode {
    /// Standard Newton-Raphson step (`J * dx = -F`).
    #[default]
    Newton,
    /// Continuation manifold tangent step (`J_aug * t = [0; 1]`).
    Tangent,
    /// Subdomain condensation pass (factors `J_AA` without overwriting voltage).
    Condense,
}

/// Immutable host transmission backbone (`[StaticPQ | StaticPV | StaticSlack | DynamicBus]`)
/// plus external augmented-entity count (`n_aux`) with a 100% invariant CSC symbolic Jacobian structure.
#[derive(Resource, Clone)]
pub struct HostGrid {
    pub n_host: usize,
    pub npq: usize,
    pub npv: usize,
    /// Number of statically eliminated 0-DOF Slack buses (`perm ∈ n_active .. n_static_buses`).
    pub n_static_slack: usize,
    /// Number of dynamic buses (`perm ∈ n_static_buses .. n_host`) in Global-Dynamic mode (`0` in Schur).
    pub n_dyn: usize,
    /// Number of external augmented entities (`perm ∈ n_host .. n_host + n_aux`).
    pub n_aux: usize,
    pub sbase: f64,
    /// Pure host-to-host transmission admittance matrix (no condensed 1-port plant GSU branches).
    pub y_host: CscMatrix<Complex64>,
    /// Conjugate-transpose mirror index table into `y_host.values()`.
    pub mirror: Vec<usize>,
    /// Precomputed invariant CSC Jacobian pattern for `[PQ | PV | Slack]`.
    pub j_pat: JacobianCache,
    /// Base scheduled net power injection `P_spec + j Q_fixed` (p.u.) in permuted host order.
    pub s_base_pu: Vec<Complex64>,
    /// Loading-direction power vector (p.u.) in permuted host order (`S_eff(alpha) = s_base + (alpha - 1) * s_dir`).
    pub s_dir_pu: Vec<Complex64>,
    /// Initial complex voltages in permuted host order.
    pub v_init: Vec<Complex64>,
    /// Permuted host index -> original full-grid bus index.
    pub perm_to_orig: Vec<usize>,
    /// Original full-grid bus index -> permuted host index (`usize::MAX` if condensed off-host).
    pub orig_to_host_perm: Vec<usize>,
    /// Total number of buses in the full physical grid (including condensed internal buses).
    pub n_orig_buses: usize,
}

impl HostGrid {
    /// Create an empty placeholder [`HostGrid`] for Constraint-SubWorld hosts whose nodal matrix
    /// is compiled on-demand in [`SolverCompile`] directly from ECS constraint entities.
    pub fn empty(n_orig_buses: usize, sbase: f64) -> Self {
        Self {
            n_host: 0,
            npq: 0,
            npv: 0,
            n_static_slack: 0,
            n_dyn: 0,
            n_aux: 0,
            sbase,
            y_host: CscMatrix::zeros(0, 0),
            mirror: Vec::new(),
            j_pat: JacobianCache::build_from_permuted(&[0], &[], 0, 0),
            s_base_pu: Vec::new(),
            s_dir_pu: Vec::new(),
            v_init: Vec::new(),
            perm_to_orig: Vec::new(),
            orig_to_host_perm: vec![usize::MAX; n_orig_buses],
            n_orig_buses,
        }
    }

    #[inline]
    pub fn n_active(&self) -> usize {
        self.npq + self.npv
    }

    #[inline]
    pub fn n_state(&self) -> usize {
        self.npv + 2 * self.npq
    }

    /// End of the contiguous static bus region (`[0 .. n_static_buses)` = Static PQ + Static PV + Static Slack).
    #[inline]
    pub fn n_static_buses(&self) -> usize {
        self.npq + self.npv + self.n_static_slack
    }

    #[inline]
    pub fn static_bus_range(&self) -> Range<usize> {
        0..self.n_static_buses()
    }

    #[inline]
    pub fn dynamic_bus_range(&self) -> Range<usize> {
        self.n_static_buses()..self.n_host
    }

    #[inline]
    pub fn aux_range(&self) -> Range<usize> {
        self.n_host..self.n_host + self.n_aux
    }

    #[inline]
    pub fn is_static_bus(&self, perm: usize) -> bool {
        perm < self.n_static_buses()
    }

    #[inline]
    pub fn is_dynamic_bus(&self, perm: usize) -> bool {
        perm >= self.n_static_buses() && perm < self.n_host
    }

    #[inline]
    pub fn is_aux_perm(&self, perm: usize) -> bool {
        perm >= self.n_host && perm < self.n_host + self.n_aux
    }

    /// Total Global matrix dimension (`n_state + 2 * n_dyn + n_aux`).
    #[inline]
    pub fn global_mat_dim(&self) -> usize {
        self.n_state() + 2 * self.n_dyn + self.n_aux
    }

    /// Closed-form Global matrix row/col for `theta / F_P` of bus `perm` (`usize::MAX` if statically eliminated).
    #[inline]
    pub fn global_va_idx(&self, perm: usize) -> usize {
        if perm < self.n_active() {
            perm
        } else if self.is_dynamic_bus(perm) {
            self.n_state() + 2 * (perm - self.n_static_buses())
        } else {
            usize::MAX
        }
    }

    /// Closed-form Global matrix row/col for `|V| / F_Q` of bus `perm` (`usize::MAX` if statically eliminated).
    #[inline]
    pub fn global_vm_idx(&self, perm: usize) -> usize {
        if perm < self.npq {
            self.n_active() + perm
        } else if self.is_dynamic_bus(perm) {
            self.n_state() + 2 * (perm - self.n_static_buses()) + 1
        } else {
            usize::MAX
        }
    }

    /// Closed-form Global matrix row/col for external augmented entity `perm ∈ n_host..n_host+n_aux`.
    #[inline]
    pub fn global_aux_idx(&self, perm: usize) -> usize {
        if self.is_aux_perm(perm) {
            self.n_state() + 2 * self.n_dyn + (perm - self.n_host)
        } else {
            usize::MAX
        }
    }

    #[inline]
    pub fn effective_s_inj(&self, perm_bus: usize, alpha: f64) -> Complex64 {
        if (alpha - 1.0).abs() <= 1e-15 {
            self.s_base_pu[perm_bus]
        } else {
            self.s_base_pu[perm_bus] + self.s_dir_pu[perm_bus] * (alpha - 1.0)
        }
    }
}

/// Immutable mapping from numerical bus indices back to source ECS entities
/// (mirroring `crate::n1`'s entity catalog for zero-overhead post-processing).
#[derive(Resource, Clone, Default)]
pub struct HostEntityCatalog {
    /// Original full-grid bus index -> source `Entity` (if extracted from a Bevy `World`).
    pub orig_bus_entities: Vec<Option<Entity>>,
    /// Permuted host bus index -> source `Entity`.
    pub host_bus_entities: Vec<Option<Entity>>,
}

/// Per-iteration numerical state owned by the host solver `World`.
#[derive(Resource, Clone)]
pub struct HostState {
    pub v: Vec<Complex64>,
    pub v_m: Vec<f64>,
    pub v_a: Vec<f64>,
    pub inv_vmag: Vec<f64>,
    /// Scratch current buffer `I = Y_host * V` for zero-alloc `csc_matvec_and_scalc`.
    pub ibus: Vec<Complex64>,
    /// Pure transmission calculated power `V * (Y_host * V)^*` (never includes `PortStampTable.s_port`).
    pub s_calc_grid: Vec<Complex64>,
    /// Total host bus calculated power `s_calc_grid + PortStampTable.s_port`.
    pub s_calc_total: Vec<Complex64>,
    /// Host residual vector `F_0` (length `n_state`).
    pub f0: Vec<f64>,
    /// Solved host state increment `dx_0` (length `n_state`).
    pub dx_0: Vec<f64>,
    /// Solved outward Schur border increment `du` (length `BorderTable::len()`).
    pub du: Vec<f64>,
    /// Solved dynamic-bus voltage increments `[d_va_0, d_vm_0, ...]` (length `2 * grid.n_dyn`, Native Global).
    pub dx_dyn: Vec<f64>,
    /// Explicit scalar state vector `z[0..n_aux]` for external augmented entities (`perm - n_host`),
    /// updated directly by the linear solver kernel alongside bus voltages `v`.
    pub z: Vec<f64>,
    /// Solved increment `dz[0..n_aux]` for external augmented entities (Native Global).
    pub dz: Vec<f64>,
    /// Continuation loading multiplier (`1.0` for standard power flow).
    pub loading_alpha: f64,
    /// Continuation loading increment `d_alpha` for the current corrector step (`0.0` in ordinary PF).
    pub d_alpha: f64,
    /// Current solve mode (`Newton`, `Tangent`, `Condense`).
    pub mode: SolveMode,
    /// Step damping factor applied in `SolverPost` (default `1.0`).
    pub damping: f64,
    /// Maximum host + border residual norm evaluated before `SolverUpdate`.
    pub max_mismatch: f64,
    /// Optional extra residual reported by plugins in `SolverPre` (e.g., internal plant mismatch).
    pub extra_mismatch: f64,
    /// If any plugin flipped an active set or requires another Newton pass, set `true`.
    pub force_continue: bool,
    /// Current iteration counter.
    pub iter: usize,
    /// True if the last linear solve used Schur fallback regularization.
    pub schur_fallback_used: bool,
    /// Last linear solver error (if any) from `SolverUpdate`.
    pub last_error: Option<String>,
}

impl HostState {
    pub fn from_grid(grid: &HostGrid) -> Self {
        let n_host = grid.n_host;
        let n_state = grid.n_state();
        let mut v_m = vec![1.0; n_host];
        let mut v_a = vec![0.0; n_host];
        let mut inv_vmag = vec![1.0; n_host];
        for (i, &vi) in grid.v_init.iter().enumerate() {
            let vm = vi.norm().max(1e-12);
            v_m[i] = vm;
            v_a[i] = vi.arg();
            inv_vmag[i] = 1.0 / vm;
        }
        Self {
            v: grid.v_init.clone(),
            v_m,
            v_a,
            inv_vmag,
            ibus: vec![Complex64::new(0.0, 0.0); n_host],
            s_calc_grid: vec![Complex64::new(0.0, 0.0); n_host],
            s_calc_total: vec![Complex64::new(0.0, 0.0); n_host],
            f0: vec![0.0; n_state],
            dx_0: vec![0.0; n_state],
            du: Vec::new(),
            dx_dyn: vec![0.0; 2 * grid.n_dyn],
            z: vec![0.0; grid.n_aux],
            dz: vec![0.0; grid.n_aux],
            loading_alpha: 1.0,
            d_alpha: 0.0,
            mode: SolveMode::Newton,
            damping: 1.0,
            max_mismatch: f64::INFINITY,
            extra_mismatch: 0.0,
            force_continue: false,
            iter: 0,
            schur_fallback_used: false,
            last_error: None,
        }
    }

    #[inline(always)]
    pub fn is_step_apply_mode(&self) -> bool {
        matches!(self.mode, SolveMode::Newton | SolveMode::Tangent) && self.last_error.is_none()
    }

    #[inline(always)]
    pub fn set_bus_polar(&mut self, i: usize, vm: f64, va: f64) {
        self.v_m[i] = vm;
        self.v_a[i] = va;
        self.inv_vmag[i] = 1.0 / vm;
        let (sin, cos) = va.sin_cos();
        self.v[i] = Complex64::new(vm * cos, vm * sin);
    }

    pub fn sync_polar_from_v(&mut self) {
        for i in 0..self.v.len() {
            let vi = self.v[i];
            let vm = vi.norm().max(1e-12);
            self.v_m[i] = vm;
            self.v_a[i] = vi.arg();
            self.inv_vmag[i] = 1.0 / vm;
        }
    }

    pub fn reset_to_init(&mut self, grid: &HostGrid) {
        self.v.copy_from_slice(&grid.v_init);
        self.sync_polar_from_v();
        self.f0.fill(0.0);
        self.dx_0.fill(0.0);
        self.du.clear();
        self.dx_dyn.resize(2 * grid.n_dyn, 0.0);
        self.dx_dyn.fill(0.0);
        self.z.resize(grid.n_aux, 0.0);
        self.z.fill(0.0);
        self.dz.resize(grid.n_aux, 0.0);
        self.dz.fill(0.0);
        self.d_alpha = 0.0;
        self.damping = 1.0;
        self.max_mismatch = f64::INFINITY;
        self.extra_mismatch = 0.0;
        self.force_continue = false;
        self.iter = 0;
        self.schur_fallback_used = false;
        self.last_error = None;
    }
}

/// Generic 1-port topological connection attaching a physical element to a host bus (`0..n_host`).
///
/// Kept strictly normalized (no `#[require]` hooks) so `bevy_archive` snapshots stay 3NF-clean
/// without implicit transient component insertion on load.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerPort {
    pub bus: usize,
}

impl PowerPort {
    #[inline]
    pub const fn new(bus: usize) -> Self {
        Self { bus }
    }
}

/// Shared per-entity 1-port algebraic contribution (power injection & `2 x 2` Jacobian block).
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct PortStamp {
    /// Complex power absorbed from the connected bus into the element (`P + jQ`, load convention).
    pub s_port: Complex64,
    /// Local `2 x 2` tangent stiffness `d(P_port, Q_port) / d(theta, |V|)`.
    pub dj: [[f64; 2]; 2],
    /// Additional residual offset `[dF_P, dF_Q]`.
    pub df: [f64; 2],
    /// Loading-direction sensitivity `[db_P, db_Q]` for continuation tangent mode.
    pub db: [f64; 2],
}

impl PortStamp {
    pub const ZERO: Self = Self {
        s_port: Complex64::new(0.0, 0.0),
        dj: [[0.0; 2]; 2],
        df: [0.0; 2],
        db: [0.0; 2],
    };

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.s_port == Complex64::new(0.0, 0.0)
            && self.dj == [[0.0; 2]; 2]
            && self.df == [0.0; 2]
            && self.db == [0.0; 2]
    }

    #[inline]
    pub fn into_entry(self, host_perm_s: usize) -> PortStampEntry {
        PortStampEntry {
            host_perm_s,
            s_port: self.s_port,
            dj: self.dj,
            df: self.df,
            db: self.db,
            kappa: 0.0,
            rq_eff: 0.0,
        }
    }
}

/// One condensed 1-port (`b = 1`) contribution stamped directly onto host bus `s`
/// with zero symbolic fill-in.
#[derive(Clone, Copy, Debug, Default)]
pub struct PortStampEntry {
    pub host_perm_s: usize,
    /// Complex power absorbed from host bus `s` into the condensed port (added to `s_calc_total[s]`).
    pub s_port: Complex64,
    /// Condensed `2 x 2` diagonal tangent stiffness `d(P_port, Q_port) / d(theta_s, |V_s|)`.
    pub dj: [[f64; 2]; 2],
    /// Condensed residual contribution `[dF_P, dF_Q]` added to host mismatch at bus `s`.
    pub df: [f64; 2],
    /// Condensed loading-direction sensitivity `[db_P, db_Q]` for CPF / tangent mode.
    pub db: [f64; 2],
    /// Optional zero-fill-in row-`P_s` elimination ratio `kappa_s = a_P / a_Q` (`0.0` if inactive).
    pub kappa: f64,
    /// Effective reactive residual `r_Q,eff` for zero-fill-in row-`P_s` elimination.
    pub rq_eff: f64,
}

/// Channel A: Inward 1-port (`b = 1`) zero-fill-in condensation table.
///
/// Cleared in `O(|entries|)` at the start of every iteration (zero full-grid scans).
/// Multiple 1-port plugins or VPPs attaching to the same host bus accumulate cleanly.
#[derive(Resource, Clone)]
pub struct PortStampTable {
    pub entries: Vec<PortStampEntry>,
    host_to_entry: Vec<u32>,
}

impl PortStampTable {
    pub fn new(n_host: usize) -> Self {
        Self {
            entries: Vec::new(),
            host_to_entry: vec![NO_PORT_ENTRY; n_host],
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        for e in &self.entries {
            self.host_to_entry[e.host_perm_s] = NO_PORT_ENTRY;
        }
        self.entries.clear();
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn get_by_host(&self, host_perm_s: usize) -> Option<&PortStampEntry> {
        let idx = self.host_to_entry[host_perm_s];
        if idx == NO_PORT_ENTRY {
            None
        } else {
            Some(&self.entries[idx as usize])
        }
    }

    #[inline]
    pub fn get_by_host_mut(&mut self, host_perm_s: usize) -> Option<&mut PortStampEntry> {
        let idx = self.host_to_entry[host_perm_s];
        if idx == NO_PORT_ENTRY {
            None
        } else {
            Some(&mut self.entries[idx as usize])
        }
    }

    /// Accumulate a 1-port condensation entry onto `entry.host_perm_s`.
    #[inline]
    pub fn accumulate(&mut self, entry: PortStampEntry) {
        let s = entry.host_perm_s;
        let idx = self.host_to_entry[s];
        if idx == NO_PORT_ENTRY {
            let new_idx = self.entries.len() as u32;
            self.host_to_entry[s] = new_idx;
            self.entries.push(entry);
        } else {
            let dst = &mut self.entries[idx as usize];
            dst.s_port += entry.s_port;
            dst.dj[0][0] += entry.dj[0][0];
            dst.dj[0][1] += entry.dj[0][1];
            dst.dj[1][0] += entry.dj[1][0];
            dst.dj[1][1] += entry.dj[1][1];
            dst.df[0] += entry.df[0];
            dst.df[1] += entry.df[1];
            dst.db[0] += entry.db[0];
            dst.db[1] += entry.db[1];
            if entry.kappa != 0.0 {
                dst.kappa = entry.kappa;
                dst.rq_eff = entry.rq_eff;
            }
        }
    }
}

/// Handle referencing one allocated outward Schur border port (`0..k`) for the current iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BorderHandle(pub usize);

/// One outward Schur border port `(U_col, W_row, C_row, phi, b_u)`.
#[derive(Clone, Debug, Default)]
pub struct BorderPort {
    /// Sparse column `U[:, p]` into host Jacobian equations (`(row_in_J0, val)`).
    pub u_col: Vec<(usize, f64)>,
    /// Sparse row `W[p, :]` reading host state `dx_0` (`(col_in_J0, val)`).
    pub w_row: Vec<(usize, f64)>,
    /// Sparse cross-coupling row `C[p, :]` reading border states `du` (`(other_port_idx, val)`).
    pub c_row: Vec<(usize, f64)>,
    /// Scalar constraint residual `phi[p]` for this border port.
    pub phi: f64,
    /// Loading-direction sensitivity `b_u[p]` for CPF / tangent mode.
    pub b_u: f64,
    /// If this port controls `|V_g|` of a host PV/Slack bus `g_perm`, records `Some(g_perm)`.
    pub host_pv_bus: Option<usize>,
    /// Physical active-power balance retained as a border row.
    pub active_balance: Option<usize>,
    /// Incident voltage pin lifted for an event, not a Q-balance row.
    pub voltage_pin: bool,
    /// External control column driving (subdomain, scalar slot).
    pub scalar_link: Option<(u64, usize)>,
    /// Optional reservation slot ID for generic modular border plugins (legacy Global path).
    pub custom_slot: Option<usize>,
}

/// Sparsity reservation for one custom border port emitted by a modular plugin into [`BorderTable`].
#[derive(Clone, Debug, Default)]
pub struct CustomBorderReservation {
    pub slot_id: usize,
    /// Host equation rows (`0..n0`) touched by this port's column `U[:, slot]`.
    pub u_rows: Vec<usize>,
    /// Host state columns (`0..n0`) read by this port's row `W[slot, :]`.
    pub w_cols: Vec<usize>,
    /// Host PV/Slack bus indices whose `|V|` border ports this port's row `C[slot, :]` may read.
    pub c_vm_buses: Vec<usize>,
    /// Other custom-port slot IDs whose columns this port's row `C[slot, :]` may read.
    pub c_custom_cols: Vec<usize>,
}

/// Registry of modular custom border reservations so `GlobalAugmentedMatrixPlugin` can reserve
/// fixed CSC slots for any plugin without hard-coding plugin types or cross-plugin imports.
#[derive(Resource, Clone, Debug, Default)]
pub struct CustomBorderRegistry {
    pub entries: Vec<CustomBorderReservation>,
    staged: Vec<CustomBorderReservation>,
    pub dirty: bool,
}

impl CustomBorderRegistry {
    pub fn clear(&mut self) {
        self.entries.clear();
        self.staged.clear();
        self.dirty = true;
    }

    /// Start a staged reservation pass in `CompileSet::BeginBorders`.
    pub fn begin_frame(&mut self) {
        self.staged.clear();
    }

    /// Push a reservation entry into the active staging buffer (returns its deterministic `slot_id`).
    pub fn push(
        &mut self,
        u_rows: Vec<usize>,
        w_cols: Vec<usize>,
        c_vm_buses: Vec<usize>,
    ) -> usize {
        self.push_with_custom_cols(u_rows, w_cols, c_vm_buses, Vec::new())
    }

    pub fn push_with_custom_cols(
        &mut self,
        u_rows: Vec<usize>,
        w_cols: Vec<usize>,
        c_vm_buses: Vec<usize>,
        c_custom_cols: Vec<usize>,
    ) -> usize {
        let slot_id = self.staged.len();
        self.staged.push(CustomBorderReservation {
            slot_id,
            u_rows,
            w_cols,
            c_vm_buses,
            c_custom_cols,
        });
        slot_id
    }

    /// Commit staged reservations in `CompileSet::FinalizeBorders`, setting `dirty = true` ONLY
    /// if the sparsity reservation changed (avoids needless Global symbolic rebuilds!).
    pub fn commit_frame(&mut self) {
        let unchanged = self.entries.len() == self.staged.len()
            && self.entries.iter().zip(self.staged.iter()).all(|(a, b)| {
                a.u_rows == b.u_rows
                    && a.w_cols == b.w_cols
                    && a.c_vm_buses == b.c_vm_buses
                    && a.c_custom_cols == b.c_custom_cols
            });
        if !unchanged {
            self.entries.clear();
            self.entries.extend(self.staged.drain(..));
            self.dirty = true;
        } else {
            self.staged.clear();
        }
    }
}

/// Per-bus 4-DOF ownership bitmask table shared across independent plugins during [`SolverValidate`].
///
/// Any plugin can claim `VA_ROW`, `VM_ROW`, `P_COL`, `Q_COL`, `HARD_P`, or `HARD_Q` bits without
/// importing any other plugin's components.
#[derive(Resource, Clone, Debug, Default)]
pub struct DofOwnershipTable {
    pub bits: Vec<u8>,
    pub subworld_mode: bool,
    pub n_islands: usize,
    pub island_of_slot: Vec<usize>,
}

impl DofOwnershipTable {
    pub const VA_ROW: u8 = 1 << 0;
    pub const VM_ROW: u8 = 1 << 1;
    pub const P_COL: u8 = 1 << 2;
    pub const Q_COL: u8 = 1 << 3;
    pub const HARD_P: u8 = 1 << 4;
    pub const HARD_Q: u8 = 1 << 5;
    /// Non-stiff island angle reference (e.g., GFM VSC behind coupling impedance) that satisfies
    /// island angle-reference checks without colliding with stiff nodal pins.
    pub const ANGLE_REF: u8 = 1 << 6;
    /// External multi-port / tie-line attachment preventing degree-1 leaf condensation of this bus.
    pub const EXTERNAL_PORT: u8 = 1 << 7;

    pub fn reset(&mut self, subworld_mode: bool, n_islands: usize, island_of_slot: Vec<usize>) {
        self.bits.clear();
        self.bits.resize(island_of_slot.len(), 0);
        self.subworld_mode = subworld_mode;
        self.n_islands = n_islands;
        self.island_of_slot = island_of_slot;
    }

    #[inline]
    pub fn has(&self, slot: usize, flag: u8) -> bool {
        self.bits.get(slot).is_some_and(|&b| (b & flag) != 0)
    }

    #[inline]
    pub fn set(&mut self, slot: usize, flag: u8) {
        if let Some(b) = self.bits.get_mut(slot) {
            *b |= flag;
        }
    }
}

/// Channel B: Outward `k`-port On-Demand Wavefront Schur table.
///
/// Handles meshed PV Q-limits, saturated POIs, cross-grid RVC, `b >= 2` VPP tie-line
/// interfaces, remote cyber control commands, and the `(k + 1)`-th CPF hyperplane —
/// all through the exact same pure-matrix `(U, W, C, phi)` representation.
#[derive(Resource, Clone)]
pub struct BorderTable {
    ports: Vec<BorderPort>,
    active_len: usize,
    perm_to_vm_border: Vec<usize>,
}

impl BorderTable {
    pub fn new(n_host: usize) -> Self {
        Self {
            ports: Vec::new(),
            active_len: 0,
            perm_to_vm_border: vec![usize::MAX; n_host],
        }
    }

    /// Clear active ports in `O(k)` while retaining inner `Vec` capacities (zero hot-loop allocs).
    #[inline]
    pub fn clear(&mut self) {
        for p in &mut self.ports[..self.active_len] {
            if let Some(g) = p.host_pv_bus.take() {
                self.perm_to_vm_border[g] = usize::MAX;
            }
            p.u_col.clear();
            p.w_row.clear();
            p.c_row.clear();
            p.phi = 0.0;
            p.b_u = 0.0;
            p.custom_slot = None;
        }
        self.active_len = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.active_len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.active_len == 0
    }

    #[inline]
    pub fn ports(&self) -> &[BorderPort] {
        &self.ports[..self.active_len]
    }

    #[inline]
    pub fn port_mut(&mut self, handle: BorderHandle) -> &mut BorderPort {
        debug_assert!(handle.0 < self.active_len);
        &mut self.ports[handle.0]
    }

    /// Split-borrow one mutable [`BorderPort`] alongside the read-only `perm_to_vm_border` table
    /// for zero-allocation in-place row/column emission.
    #[inline]
    pub fn port_mut_with_vm_map(&mut self, handle: BorderHandle) -> (&mut BorderPort, &[usize]) {
        debug_assert!(handle.0 < self.active_len);
        (&mut self.ports[handle.0], &self.perm_to_vm_border)
    }

    /// Allocate one empty border port and return its [`BorderHandle`].
    /// If `host_pv_bus` is `Some(g_perm)`, registers `g_perm -> handle` for O(1) cross-plugin lookup.
    #[inline]
    pub fn alloc_port(&mut self, host_pv_bus: Option<usize>) -> BorderHandle {
        let idx = self.active_len;
        if idx == self.ports.len() {
            self.ports.push(BorderPort::default());
        }
        let port = &mut self.ports[idx];
        port.u_col.clear();
        port.w_row.clear();
        port.c_row.clear();
        port.phi = 0.0;
        port.b_u = 0.0;
        port.host_pv_bus = host_pv_bus;
        port.active_balance = None;
        port.voltage_pin = false;
        port.scalar_link = None;
        port.custom_slot = None;
        if let Some(g) = host_pv_bus {
            self.perm_to_vm_border[g] = idx;
        }
        self.active_len += 1;
        BorderHandle(idx)
    }

    /// Allocate one border port tagged with a plugin-reserved `custom_slot` for Global matrix mapping.
    #[inline]
    pub fn alloc_custom_port(&mut self, custom_slot: usize) -> BorderHandle {
        let handle = self.alloc_port(None);
        self.ports[handle.0].custom_slot = Some(custom_slot);
        handle
    }

    /// O(1) lookup: returns the border port index controlling `|V_g|` for host PV bus `g_perm`, if active.
    #[inline]
    pub fn vm_border_of(&self, host_perm: usize) -> Option<usize> {
        let idx = self.perm_to_vm_border[host_perm];
        if idx == usize::MAX { None } else { Some(idx) }
    }

    #[inline]
    pub fn perm_to_vm_border(&self) -> &[usize] {
        &self.perm_to_vm_border
    }
}

/// Explicit deterministic commands pushed into [`HostCommandPipe`] (zero `Changed<T>`).
#[derive(Clone, Debug)]
pub enum HostCommand {
    /// Set continuation loading multiplier `alpha` (default `1.0`).
    SetLoading(f64),
    /// Switch solver mode (`Newton`, `Tangent`, `Condense`).
    SetSolveMode(SolveMode),
    /// Reset host voltages to `HostGrid::v_init`.
    ResetVoltagesToInit,
    /// Override host voltages directly (in permuted host order).
    SetVoltages(Vec<Complex64>),
}

/// Deterministic FIFO command pipe drained explicitly by [`super::host::KronHost`].
#[derive(Resource, Default, Clone, Debug)]
pub struct HostCommandPipe {
    pub queue: Vec<HostCommand>,
}

impl HostCommandPipe {
    #[inline]
    pub fn push(&mut self, cmd: HostCommand) {
        self.queue.push(cmd);
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }
}

/// Solver tuning options stored as a resource inside the host `World`.
#[derive(Resource, Clone, Copy, Debug)]
pub struct HostSolveOptions {
    pub tol: f64,
    pub max_iter: usize,
    pub use_fused_schur: bool,
    pub schur_damping: f64,
    pub strip_width_override: Option<usize>,
    pub reset_voltages_before_solve: bool,
    /// When `true`, run pure-matrix recursive DC power-flow initialization (`KronHost::dc_initialize`)
    /// after resetting voltages before Newton iterations (handles 150-deg Yd5 phase shifters and
    /// 0-Slack droop references cleanly from a flat `1.0∠0°` cold start).
    pub init_with_dc: bool,
}

impl Default for HostSolveOptions {
    fn default() -> Self {
        Self {
            tol: 1e-8,
            max_iter: 30,
            use_fused_schur: true,
            schur_damping: 1e-10,
            strip_width_override: None,
            reset_voltages_before_solve: true,
            init_with_dc: false,
        }
    }
}

impl HostSolveOptions {
    #[inline]
    pub fn strip_width(&self, n_state: usize) -> usize {
        if let Some(b) = self.strip_width_override {
            return b.max(1);
        }
        let target_bytes = 256 * 1024usize;
        let row_bytes = (n_state * std::mem::size_of::<f64>()).max(1);
        (target_bytes / row_bytes).clamp(4, 32)
    }
}

/// Fine-grained phase timings recorded by the pure-matrix kernel.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostTimings {
    pub pre_update: Duration,
    pub assemble: Duration,
    pub factor: Duration,
    pub resolve: Duration,
    pub schur: Duration,
    pub post_update: Duration,
}

impl HostTimings {
    pub fn total(&self) -> Duration {
        self.pre_update + self.assemble + self.factor + self.resolve + self.schur + self.post_update
    }
}
