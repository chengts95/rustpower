//! Sparse rows and columns index [x0, u]. No CPF coordinate is included.
use super::super::*;
use crate::qlim::kernels::{
    BoxBranch as Branch, LocalPvMode, RemoteMode, evaluate_box_mcp, remote_slopes,
};
use bevy_app::App;
use bevy_ecs::prelude::*;
pub type Sparse = Vec<(usize, f64)>;

#[derive(Clone, Debug, PartialEq, Eq, Hash, Ord, PartialOrd)]
pub struct EventId {
    /// Ordered subdomain ElementIds, root excluded. Entity is world-local.
    pub path: Vec<u64>,
    pub entity: Entity,
    pub channel: &'static str,
    pub member: usize,
    pub upper: bool,
}
#[derive(Clone, Debug)]
pub struct ConstraintEvent {
    pub id: EventId,
    pub bus: usize,
    pub release: bool,
    pub value: f64,
    pub scale: f64,
    pub row: Sparse,
    pub h_lambda: f64,
    pub column: Sparse,
    /// Direct term I+L after local elimination.
    pub direct: f64,
    /// Cross terms of I+L from shared eliminated degrees of freedom.
    pub coupling: Vec<(EventId, f64)>,
    pub correction: f64,
    pub exhausted: bool,
    /// The local elimination loses rank at this face.
    pub singular: bool,
    pub lift: Option<usize>,
    pub recovery: [f64; 2],
    /// Direct derivative of h with respect to a local port power [P,Q].
    pub(crate) balance: Option<(usize, [f64; 2])>,
}
impl ConstraintEvent {
    pub fn tolerance(&self, abs: f64, rel: f64) -> f64 {
        abs + rel * self.scale
    }
}
#[derive(Resource, Default, Clone)]
pub struct EventTable {
    pub(crate) active: bool,
    /// Keep the physical KKT reduction and recursive arc, omit event derivatives.
    pub(crate) scalar_only: bool,
    index: std::collections::HashMap<EventId, usize>,
    // Last free operating voltage. Frozen evaluations extend exactly its
    // affine droop segment, even across multiple breakpoints.
    pub(crate) anchors: std::collections::HashMap<Entity, f64>,
    pub(crate) local_ports: Vec<LocalPort>,
    pub events: Vec<ConstraintEvent>,
    pub kkt: f64,
    /// One byte per physical projection, to distinguish a change of face
    /// from a smooth sign reversal without forming any event ports.
    pub(crate) faces: Vec<u8>,
    pub(crate) locate: Option<EventId>,
    pub(crate) tree: super::recursive::Tree,
    pub(crate) selected: Vec<(EventId, Option<usize>)>,
    pub(crate) eta: Vec<f64>,
    pub(crate) recovery: Vec<(EventId, [f64; 2])>,
}
impl EventTable {
    pub fn get(&self, id: &EventId) -> Option<&ConstraintEvent> {
        self.events.get(*self.index.get(id)?)
    }
    pub fn register(&mut self, mut event: ConstraintEvent) {
        if event.id.path == self.tree.path {
            event.bus += self.tree.offset;
        }
        debug_assert!(!self.scalar_only);
        self.index.insert(event.id.clone(), self.events.len());
        self.events.push(event)
    }
}
/// Condensed one-port data, staged until the host has assigned all
/// voltage and actuator slots. Power uses the load convention.
#[derive(Clone)]
pub(crate) struct LocalPort {
    pub event: ConstraintEvent,
    pub perm: usize,
    pub normal: [f64; 3],
    pub power: [f64; 2],
    pub aux_power: f64,
    pub response: Vec<f64>,
}
impl EventTable {
    pub(crate) fn anchor(&mut self, entity: Entity, vm: f64, frozen: bool) -> f64 {
        if !frozen {
            self.anchors.insert(entity, vm);
        }
        *self.anchors.entry(entity).or_insert(vm)
    }
    pub(crate) fn audit(&mut self, r: f64) {
        self.kkt = if r.is_finite() {
            self.kkt.max(r.abs())
        } else {
            f64::INFINITY
        };
    }
    pub(crate) fn local_port(
        &self,
        entity: Entity,
        perm: usize,
        channel: &'static str,
        member: usize,
        upper: bool,
        release: bool,
        value: f64,
        scale: f64,
    ) -> LocalPort {
        LocalPort {
            perm,
            normal: [0.; 3],
            power: [0.; 2],
            aux_power: 0.,
            response: Vec::new(),
            event: ConstraintEvent {
                id: EventId {
                    path: self.tree.path.clone(),
                    entity,
                    channel,
                    member,
                    upper,
                },
                bus: 0,
                release,
                value,
                scale,
                row: vec![],
                column: vec![],
                h_lambda: 0.,
                direct: 1.,
                coupling: vec![],
                correction: 0.,
                exhausted: false,
                singular: false,
                lift: None,
                recovery: [1., 0.],
                balance: None,
            },
        }
    }
}

pub(crate) fn publish_local(
    g: Res<HostGrid>,
    b: Res<BorderTable>,
    mut t: ResMut<EventTable>,
    pins: Query<(
        &PermIdx,
        &DynamicAugmentedBus,
        Option<&LocalPReaction>,
        Option<&PinVa>,
    )>,
    slots: Query<(Option<&PermIdx>, &VscState)>,
) {
    if t.local_ports.is_empty() {
        return;
    }
    let t = &mut *t;
    for port in &t.local_ports {
        let i = port.perm;
        let mut e = port.event.clone();
        e.bus = g.perm_to_orig[i] + t.tree.offset;
        let angle = va(&g, i);
        let mag = vm(&g, &b, i);
        let aux = slots
            .get(e.id.entity)
            .ok()
            .and_then(|(p, st)| actuator(&g, st.border_handle, p));
        for (j, h) in [angle, mag, aux].into_iter().zip(port.normal) {
            if let Some(j) = j
                && h != 0.
            {
                e.row.push((j, h));
            }
        }
        if let Some(j) = aux
            && port.aux_power != 0.
        {
            e.column.push((j, port.aux_power));
        }
        let [dp, dq] = port.power;
        let mut p_row = angle.or_else(|| {
            b.ports()
                .iter()
                .position(|p| p.active_balance == Some(i))
                .map(|j| g.n_state() + j)
        });
        let mut q_row = mag.filter(|&j| {
            j < g.n_state() || g.is_dynamic_bus(i) || !b.ports()[j - g.n_state()].voltage_pin
        });
        if g.is_dynamic_bus(i)
            && let Some((_, db, r, pin)) = pins.iter().find(|(p, ..)| p.0 == i)
        {
            if pin.is_some()
                && (db.sole_va_on_island || r.is_some_and(|r| r.branch == Branch::Interior))
            {
                p_row = None;
            }
            if db.q_mode == Some(LocalPvMode::Pv) {
                q_row = None;
            }
        }
        if let Some(j) = p_row
            && dp != 0.
        {
            e.column.push((j, dp));
        }
        if let Some(j) = q_row
            && dq != 0.
        {
            e.column.push((j, dq));
        }
        for other in &mut t.events {
            if let Some((bus, [hp, hq])) = other.balance
                && bus == i
            {
                other.coupling.push((e.id.clone(), -hp * dp - hq * dq));
            }
        }
        t.index.insert(e.id.clone(), t.events.len());
        t.events.push(e);
    }
}
fn reset(mut t: ResMut<EventTable>) {
    t.index.clear();
    t.events.clear();
    t.local_ports.clear();
    t.kkt = 0.;
    t.faces.clear();
    t.eta.clear();
    t.tree.reset();
    t.recovery.clear()
}
fn lift(t: Res<EventTable>, mut b: ResMut<BorderTable>) {
    for (id, p) in &t.selected {
        let Some(p) = *p else { continue };
        if id.path != t.tree.path {
            continue;
        }
        if b.vm_border_of(p).is_none() {
            b.alloc_port(Some(p));
        }
    }
}
#[derive(Resource, Default)]
pub(crate) struct EventCheckpoint(pub EventTable);

pub(crate) fn install(app: &mut App) {
    if app.world().contains_resource::<EventTable>() {
        return;
    }
    // A standalone device host may have no network control plugin.
    // It still needs the same freeze/free signal as a compiled v2 host.
    app.init_resource::<QlimControlConfig>()
        .init_resource::<EventTable>()
        .init_resource::<EventCheckpoint>();
    app.add_systems(
        SolverSaveCheckpoint,
        |t: Res<EventTable>, mut ck: ResMut<EventCheckpoint>| {
            if !t.scalar_only {
                ck.0.clone_from(&t);
            } else if !ck.0.scalar_only {
                ck.0 = EventTable {
                    scalar_only: true,
                    ..Default::default()
                };
            }
        },
    );
    app.add_systems(
        SolverRollback,
        |mut t: ResMut<EventTable>, ck: Res<EventCheckpoint>| {
            if ck.0.scalar_only {
                // The next pre pass rebuilds the arc and scalar audit.
                t.anchors.clear();
            } else {
                t.clone_from(&ck.0);
            }
        },
    );
    app.add_systems(
        SolverPre,
        (
            reset.in_set(PreSet::FlushPluginCommands),
            publish_local
                .after(EmitEvents)
                .after(PreSet::EmitDynamicBuses)
                .before(PreSet::EmitOuterBorders),
            lift.after(PreSet::RegisterVmBorders)
                .before(PreSet::EmitBorders),
        )
            .run_if(enabled),
    );
}
pub(crate) fn enabled(t: Option<Res<EventTable>>) -> bool {
    t.is_some_and(|t| t.active)
}
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct EmitEvents;
macro_rules! register {
 ($($name:ident => $system:ident),*) => {$(
 pub(crate) fn $name(app:&mut App) {
 app.add_systems(SolverPre,$system.in_set(EmitEvents).after(PreSet::EmitDynamicBuses).before(PreSet::EmitOuterBorders).run_if(enabled));
 }
 )*};
}
register!(external_events=>external, tie_events=>interchange, cross_events=>cross, meshed_events=>pv, terminal_events=>terminal, remote_events=>remote, slack_events=>slack, star_events=>star, poi_events=>poi);
fn local(m: LocalPvMode) -> Branch {
    match m {
        LocalPvMode::Pv => Branch::Interior,
        LocalPvMode::QMax => Branch::Upper,
        LocalPvMode::QMin => Branch::Lower,
    }
}
fn group(m: RemoteMode) -> Branch {
    match m {
        RemoteMode::Regulating => Branch::Interior,
        RemoteMode::AtMax => Branch::Upper,
        RemoteMode::AtMin => Branch::Lower,
    }
}
fn scaled(r: &[(usize, f64)], s: f64) -> Sparse {
    r.iter().map(|&(i, v)| (i, s * v)).collect()
}
pub(super) fn vm(g: &HostGrid, b: &BorderTable, p: usize) -> Option<usize> {
    if g.global_vm_idx(p) != usize::MAX {
        Some(g.global_vm_idx(p))
    } else {
        b.vm_border_of(p).map(|i| g.n_state() + i)
    }
}
pub(crate) fn va(g: &HostGrid, i: usize) -> Option<usize> {
    let j = g.global_va_idx(i);
    (j != usize::MAX).then_some(j)
}
pub(crate) fn actuator(
    g: &HostGrid,
    h: Option<BorderHandle>,
    p: Option<&PermIdx>,
) -> Option<usize> {
    h.map(|h| g.n_state() + h.0).or_else(|| {
        p.filter(|p| g.is_aux_perm(p.0))
            .map(|p| g.global_aux_idx(p.0))
    })
}
struct BoxPort {
    entity: Entity,
    channel: &'static str,
    bus: usize,
    branch: Branch,
    m: f64,
    x: f64,
    set: f64,
    lo: f64,
    hi: f64,
}
impl BoxPort {
    fn audit(&self, t: &mut EventTable) {
        let Self {
            x, m, set, hi, lo, ..
        } = *self;
        // Independent gamma=1 median on the original actuator and sensor.
        t.audit(if [x, m, set].iter().all(|v| v.is_finite()) {
            (x - set).max(m - hi).min(m - lo)
        } else {
            f64::INFINITY
        });
        t.faces.push(self.branch as u8);
    }
    fn emit(&self, t: &mut EventTable, mut stamp: impl FnMut(&mut ConstraintEvent, f64)) {
        let Self {
            entity,
            channel,
            bus,
            branch,
            m,
            x,
            set,
            lo,
            hi,
        } = *self;
        self.audit(t);
        if t.scalar_only || lo >= hi {
            return;
        }
        let ev = evaluate_box_mcp(m, x, set, lo, hi, 1.);
        let release = branch != Branch::Interior;
        for (upper, bound, gap, side, s) in [
            (true, hi, ev.upper_gap, Branch::Upper, 1.),
            (false, lo, ev.lower_gap, Branch::Lower, -1.),
        ] {
            if !bound.is_finite() || release && branch != side {
                continue;
            }
            // Restrict the oriented gap to the incident manifold.
            let value = if release {
                s * (x - set)
            } else {
                gap + s * (x - set)
            };
            let scale = if release {
                set.abs().max(x.abs())
            } else {
                bound.abs().max(m.abs())
            };
            let mut e = ConstraintEvent {
                id: EventId {
                    path: t.tree.path.clone(),
                    entity,
                    channel,
                    upper,
                    member: 0,
                },
                bus,
                release,
                value,
                scale,
                row: vec![],
                column: vec![],
                h_lambda: 0.,
                direct: 0.,
                coupling: vec![],
                correction: 0.,
                exhausted: false,
                singular: false,
                lift: None,
                recovery: [0.; 2],
                balance: None,
            };
            stamp(&mut e, s);
            t.register(e);
        }
    }
    // Native pin eliminates the actuator. Its physical power row is the
    // incident guard, and on release the roles of sensor and power reverse.
    fn reaction(
        &self,
        t: &mut EventTable,
        j: usize,
        i: usize,
        q: bool,
        (r, dl, df): (Sparse, f64, f64),
    ) {
        self.emit(t, |e, s| {
            e.column.push((j, s));
            if e.release {
                e.row.push((j, s));
            } else {
                e.row = scaled(&r, s);
                e.h_lambda = s * dl;
                e.correction = s * df;
                e.balance = Some((i, if q { [0., s] } else { [s, 0.] }));
            }
        })
    }
    fn explicit(
        &self,
        t: &mut EventTable,
        j: usize,
        sensor: Option<usize>,
        gamma: f64,
        u: &[(usize, f64)],
    ) {
        self.emit(t, |e, s| {
            if e.release {
                if let Some(i) = sensor {
                    e.row.push((i, s))
                }
                e.column.push((j, s));
                e.column.extend(scaled(u, -s));
            } else {
                e.row.push((j, s));
                e.column.push((j, s * gamma))
            }
        })
    }
}

// Derivative of one physical complex power row with condensed one-port stamps.
fn power(
    g: &HostGrid,
    b: &BorderTable,
    p: &PortStampTable,
    z: &HostState,
    i: usize,
    q: bool,
) -> (Sparse, f64, f64) {
    let mut row = vec![];
    let part = |v: num_complex::Complex64| if q { v.im } else { v.re };
    let mut da = 0.;
    let mut dv = part(z.s_calc_grid[i]) * z.inv_vmag[i];
    for k in g.y_host.col_offsets()[i]..g.y_host.col_offsets()[i + 1] {
        let j = g.y_host.row_indices()[k];
        let c = z.v[i] * (g.y_host.values()[g.mirror[k]] * z.v[j]).conj();
        let a = if q { -c.re } else { c.im };
        if i != j {
            da -= a;
            if let Some(j) = va(g, j) {
                row.push((j, a))
            }
        }
        if j == i {
            dv += part(c) * z.inv_vmag[i]
        } else if let Some(col) = vm(g, b, j) {
            row.push((col, part(c) * z.inv_vmag[j]))
        }
    }
    let mut dl = -part(g.s_dir_pu[i]);
    let mut df = 0.;
    if let Some(pe) = p.get_by_host(i) {
        let r = q as usize;
        da += pe.dj[r][0];
        dv += pe.dj[r][1];
        dl += pe.db[r];
        df = pe.df[r]
    }
    if let Some(i) = va(g, i) {
        row.push((i, da))
    }
    if let Some(j) = vm(g, b, i) {
        row.push((j, dv))
    }
    (row, dl, df)
}
fn embed(
    g: &HostGrid,
    b: &mut BorderTable,
    p: &PortStampTable,
    z: &HostState,
    i: usize,
    kappa: f64,
) {
    let Some(h) = b.vm_border_of(i) else { return };
    let h = BorderHandle(h);
    emit_host_pv_border_pure(g, p, b, z, i, h, 0.);
    let port = b.port_mut(h);
    if kappa != 0. {
        let dq = port
            .c_row
            .iter()
            .filter(|(j, _)| *j == h.0)
            .map(|x| x.1)
            .sum::<f64>();
        port.u_col.push((i, -kappa * dq));
    }
    port.voltage_pin = true;
    port.w_row.clear();
    port.c_row = vec![(h.0, 1.)];
    port.b_u = -host_bus_dalpha_pq(g, p, i, false).1;
}
fn pv(
    g: Res<HostGrid>,
    mut b: ResMut<BorderTable>,
    p: Res<PortStampTable>,
    z: Res<HostState>,
    cfg: Option<Res<QlimControlConfig>>,
    mut t: ResMut<EventTable>,
    q: Query<(Entity, &MeshedPvSpec, &MeshedPvState)>,
) {
    if !cfg.is_some_and(|c| c.enable_local_qlim && c.qlim_active) {
        return;
    }
    for (entity, s, st) in &q {
        let a = s.local;
        let i = a.perm_bus;
        let m = z.s_calc_total[i].im - z.loading_alpha * a.q_fixed_pu;
        let reg = st.mode == LocalPvMode::Pv;
        let port = BoxPort {
            entity,
            bus: a.orig_bus,
            channel: "PV",
            branch: local(st.mode),
            m,
            x: z.v_m[i],
            set: a.v_set_pu,
            lo: a.q_min_pu,
            hi: a.q_max_pu,
        };
        if t.scalar_only {
            port.audit(&mut t);
            continue;
        }
        if reg {
            embed(&g, &mut b, &p, &z, i, 0.)
        }
        let (r, dl, df) = power(&g, &b, &p, &z, i, true);
        port.emit(&mut t, |e, s| {
            if let Some(j) = vm(&g, &b, i) {
                e.column.push((j, s));
                if e.release {
                    e.row.push((j, s))
                }
            }
            if reg {
                e.lift = Some(i);
                e.row = scaled(&r, s);
                e.balance = Some((i, [0., s]));
                e.h_lambda = s * dl;
                e.correction = s * df;
            }
        });
    }
}
fn terminal(
    g: Res<HostGrid>,
    b: Res<BorderTable>,
    z: Res<HostState>,
    cfg: Option<Res<QlimControlConfig>>,
    mut t: ResMut<EventTable>,
    q: Query<(Entity, &TerminalUnitSpec, &TerminalUnitState)>,
) {
    if !cfg.is_some_and(|c| c.enable_local_qlim && c.qlim_active) {
        return;
    }
    for (entity, a, st) in &q {
        let i = a.host_perm_s;
        let port = BoxPort {
            entity,
            bus: a.orig_g,
            channel: "Terminal",
            branch: local(st.mode),
            m: st.q_gen_pu,
            x: st.v_m,
            set: a.v_set_pu,
            lo: a.q_min_pu,
            hi: a.q_max_pu,
        };
        if t.scalar_only {
            port.audit(&mut t);
            continue;
        }
        let l =
            a.admittance()
                .linearize(st.v_g, st.v_m, st.inv_vm, z.v[i], z.v_m[i], z.inv_vmag[i]);
        let reg = st.mode == LocalPvMode::Pv;
        let inv = if reg {
            [-l.j_gg[0][1] / l.j_gg[0][0], 1.]
        } else {
            let j = math::invert_2x2(l.j_gg);
            [j[0][1], j[1][1]]
        };
        let v = if reg { l.j_gg[1] } else { [0., 1.] };
        let dot = |x: [f64; 2]| x[0] * v[0] + x[1] * v[1];
        let u = math::mat2_vec(l.j_sg, inv);
        port.emit(&mut t, |e, s| {
            for (k, col) in [va(&g, i), vm(&g, &b, i)].into_iter().enumerate() {
                if let Some(j) = col {
                    let direct = if reg { l.j_gs[1][k] } else { 0. };
                    e.row
                        .push((j, s * (direct - dot([st.l_gs[0][k], st.l_gs[1][k]]))));
                    e.column.push((j, -s * u[k]));
                }
            }
            e.direct = dot(inv);
            e.recovery = inv.map(|x| -s * x);
            e.h_lambda = s * (dot(st.inv_da) - if reg { a.q_fixed_pu } else { 0. });
            e.correction = -s * dot(st.inv_fg);
        });
    }
}

// A clipped affine member changes one column of the group Jacobian.
// The outermost endpoint is represented by the group box itself.
fn member(
    t: &mut EventTable,
    a: &BoxPort,
    j: usize,
    k: usize,
    bus: usize,
    lo: f64,
    hi: f64,
    at: f64,
    u: Sparse,
) {
    if a.branch != Branch::Interior || hi <= lo {
        return;
    }
    for (upper, bound, s) in [(true, hi, 1.), (false, lo, -1.)] {
        if !(a.lo < bound && bound < a.hi) {
            continue;
        }
        let release = s * (at - bound) > 0.;
        let orient = if release { -s } else { s };
        t.register(ConstraintEvent {
            id: EventId {
                path: t.tree.path.clone(),
                entity: a.entity,
                channel: a.channel,
                member: k + 1,
                upper,
            },
            bus,
            release,
            value: orient * (a.m - bound),
            scale: a.m.abs().max(bound.abs()),
            row: vec![(j, orient)],
            h_lambda: 0.,
            column: scaled(&u, -s),
            direct: 1.,
            coupling: vec![],
            correction: 0.,
            exhausted: false,
            singular: false,
            lift: None,
            recovery: [0.; 2],
            balance: None,
        });
    }
}
fn remote(
    g: Res<HostGrid>,
    b: Res<BorderTable>,
    z: Res<HostState>,
    cfg: Option<Res<QlimControlConfig>>,
    mut t: ResMut<EventTable>,
    q: Query<(Entity, &RemoteRvcSpec, &RemoteRvcState)>,
) {
    let Some(cfg) = cfg else { return };
    for (entity, s, st) in &q {
        let Some(h) = st.border_handle else { continue };
        let j = g.n_state() + h.0;
        let r = &s.group;
        let i = r.target_perm_bus;
        let a = BoxPort {
            entity,
            channel: "RemoteRvc",
            bus: r.target_orig_bus,
            branch: group(st.mode),
            m: st.lambda,
            x: z.v_m[i],
            set: st.v_set_pu,
            lo: r.lambda_min,
            hi: r.lambda_max,
        };
        if t.scalar_only {
            a.audit(&mut t);
            continue;
        }
        let u: Sparse = r
            .members
            .iter()
            .zip(remote_slopes(r, st.lambda))
            .map(|(m, v)| (g.n_active() + m.perm_bus, -v))
            .collect();
        a.explicit(&mut t, j, vm(&g, &b, i), cfg.gamma_scale * r.b_scale, &u);
        for (k, m) in r.members.iter().enumerate() {
            member(
                &mut t,
                &a,
                j,
                k,
                m.orig_bus,
                (m.q_min_pu - m.q0_pu) / m.alpha,
                (m.q_max_pu - m.q0_pu) / m.alpha,
                st.branch_lambda,
                vec![(g.n_active() + m.perm_bus, -m.alpha)],
            );
        }
    }
}
#[allow(clippy::too_many_arguments)]
fn slack(
    g: Res<HostGrid>,
    b: Res<BorderTable>,
    p: Res<PortStampTable>,
    z: Res<HostState>,
    mut t: ResMut<EventTable>,
    active: Query<(
        Entity,
        &HostBusIndex,
        &PinVa,
        &LocalActiveSlack,
        &LocalPReaction,
        Option<&DynamicAugmentedBus>,
    )>,
    reactive: Query<(
        Entity,
        &HostBusIndex,
        &PinVm,
        &LocalReactiveCtrl,
        &LocalQReaction,
    )>,
    ds: Query<(Entity, &DistributedSlack, &CoordValue, Option<&PermIdx>)>,
    rvc: Query<(Entity, &CoordinatedRvc, &CoordValue, Option<&PermIdx>)>,
    cfg: Res<QlimControlConfig>,
) {
    let n = g.n_state();
    for (entity, i, pin, s, v, db) in &active {
        if !s.enforce_limits {
            continue;
        }
        let i = i.0;
        if i >= g.n_host {
            continue;
        }
        let a = BoxPort {
            entity,
            channel: "LocalP",
            bus: g.perm_to_orig[i],
            branch: v.branch,
            m: s.base_pu + v.value,
            x: z.v_a[i],
            set: pin.target_va_rad,
            lo: s.min_pu,
            hi: s.max_pu,
        };
        if t.scalar_only {
            a.audit(&mut t);
            continue;
        }
        if let Some(h) = v.border_handle {
            a.explicit(&mut t, n + h.0, Some(i), 1., &vec![(i, -1.)])
        } else if db.is_some_and(|db| !db.sole_va_on_island) {
            a.reaction(
                &mut t,
                g.global_va_idx(i),
                i,
                false,
                power(&g, &b, &p, &z, i, false),
            );
        } else if i >= g.n_active() {
            let (r, dl, df) = power(&g, &b, &p, &z, i, false);
            a.emit(&mut t, |e, s| {
                e.row = scaled(&r, s);
                e.balance = Some((i, [s, 0.]));
                e.h_lambda = s * dl;
                e.correction = s * df;
                e.exhausted = true
            });
        }
    }
    for (entity, i, pin, s, v) in &reactive {
        if !s.enforce_limits {
            continue;
        }
        if g.is_dynamic_bus(i.0) && cfg.enable_local_qlim && cfg.qlim_active {
            let a = BoxPort {
                entity,
                channel: "PV",
                bus: g.perm_to_orig[i.0],
                branch: v.branch,
                m: s.base_pu + v.value,
                x: z.v_m[i.0],
                set: pin.target_vm_pu,
                lo: s.min_pu,
                hi: s.max_pu,
            };
            if t.scalar_only {
                a.audit(&mut t);
                continue;
            }
            a.reaction(
                &mut t,
                g.global_vm_idx(i.0),
                i.0,
                true,
                power(&g, &b, &p, &z, i.0, true),
            );
        } else if let Some(h) = v.border_handle {
            let j = g.n_active() + i.0;
            BoxPort {
                entity,
                channel: "LocalQ",
                bus: g.perm_to_orig[i.0],
                branch: v.branch,
                m: s.base_pu + v.value,
                x: z.v_m[i.0],
                set: pin.target_vm_pu,
                lo: s.min_pu,
                hi: s.max_pu,
            }
            .explicit(&mut t, n + h.0, Some(j), 1., &[(j, -1.)]);
        }
    }
    for (entity, s, v, perm) in &ds {
        if !s.enforce_limits {
            continue;
        }
        let Some(j) = actuator(&g, v.border_handle, perm) else {
            continue;
        };
        let (lo, hi) = bounds(&s.members);
        let a = BoxPort {
            entity,
            channel: "DistributedSlack",
            bus: s.sensor_orig,
            branch: Branch::Interior,
            m: v.value,
            x: 0.,
            set: 0.,
            lo,
            hi,
        };
        if t.scalar_only {
            a.audit(&mut t);
            continue;
        }
        a.emit(&mut t, |e, s| {
            e.exhausted = true;
            e.row.push((j, s))
        });
        for (k, m) in s.members.iter().enumerate() {
            let Some(row) = va(&g, m.perm)
                .or_else(|| (m.perm == s.sensor_perm && v.border_handle.is_some()).then_some(j))
            else {
                continue;
            };
            member(
                &mut t,
                &a,
                j,
                k,
                m.orig,
                (m.min_pu - m.base_pu) / m.weight,
                (m.max_pu - m.base_pu) / m.weight,
                v.branch_rho.unwrap_or(v.value),
                vec![(row, -m.weight)],
            );
        }
    }
    for (entity, s, v, perm) in &rvc {
        if !s.enforce_limits {
            continue;
        }
        let Some(j) = actuator(&g, v.border_handle, perm) else {
            continue;
        };
        let (lo, hi) = bounds(&s.members);
        let a = BoxPort {
            entity,
            channel: "CoordinatedRvc",
            bus: s.sensor_orig,
            branch: v.branch,
            m: v.value,
            x: z.v_m[s.sensor_perm],
            set: s.target_vm_pu,
            lo,
            hi,
        };
        if t.scalar_only {
            a.audit(&mut t);
            continue;
        }
        let mut u = vec![];
        for (k, m) in s.members.iter().enumerate() {
            let l = (m.min_pu - m.base_pu) / m.weight;
            let h = (m.max_pu - m.base_pu) / m.weight;
            let Some(row) = vm(&g, &b, m.perm) else {
                continue;
            };
            let col = (row, -m.weight);
            if l <= v.value && v.value <= h {
                u.push(col)
            }
            member(
                &mut t,
                &a,
                j,
                k,
                m.orig,
                l,
                h,
                v.branch_rho.unwrap_or(v.value),
                vec![col],
            );
        }
        a.explicit(&mut t, j, vm(&g, &b, s.sensor_perm), 1., &u);
    }
}
fn bounds(m: &[CoordMember]) -> (f64, f64) {
    m.iter()
        .filter(|x| x.weight > 0.)
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| {
            (
                l.min((x.min_pu - x.base_pu) / x.weight),
                h.max((x.max_pu - x.base_pu) / x.weight),
            )
        })
}
fn star(
    g: Res<HostGrid>,
    b: Res<BorderTable>,
    z: Res<HostState>,
    mut t: ResMut<EventTable>,
    native: Option<Res<NativeGlobalWorkspace>>,
    q: Query<(
        Entity,
        &PowerPort,
        &StarPlant,
        &StarPlantState,
        Option<&PermIdx>,
    )>,
) {
    for (entity, p, s, st, perm) in &q {
        if !s.in_service || !s.enforce_limits {
            continue;
        }
        let i = p.bus;
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let mut u = vec![];
        let mut slopes = vec![];
        for (idx, (unit, v)) in s.units.iter().zip(&st.units).enumerate() {
            if unit.alpha == 0. {
                continue;
            }
            let l = (unit.q_min_pu - unit.q0_pu) / unit.alpha;
            let h = (unit.q_max_pu - unit.q0_pu) / unit.alpha;
            lo = lo.min(l);
            hi = hi.max(h);
            if t.scalar_only {
                continue;
            }
            let mut entries = vec![];
            let vg = v.v_g;
            let lin = unit.branch.to_two_port_admittance().linearize(
                vg,
                vg.norm(),
                vg.norm().recip(),
                z.v[i],
                z.v_m[i],
                z.inv_vmag[i],
            );
            let col = math::mat2_vec(
                lin.j_sg,
                math::mat2_vec(math::invert_2x2(lin.j_gg), [0., unit.alpha]),
            );
            if let Some(i) = va(&g, i) {
                entries.push((i, col[0]))
            }
            if let Some(j) = vm(&g, &b, i) {
                entries.push((j, col[1]))
            }
            if l <= st.lambda && st.lambda <= h {
                u.extend_from_slice(&entries)
            }
            slopes.push((idx, l, h, v.saturated, entries));
        }
        let a = BoxPort {
            entity,
            channel: "StarPlant",
            bus: g.perm_to_orig[i],
            branch: group(st.mode),
            m: st.lambda,
            x: z.v_m[i],
            set: s.v_set_pu,
            lo,
            hi,
        };
        if let Some(j) =
            actuator(&g, st.border_handle, perm).filter(|_| st.mode == RemoteMode::Regulating)
        {
            a.explicit(&mut t, j, vm(&g, &b, i), 1., &u);
            for (idx, l, h, sat, col) in slopes {
                let at = if !sat {
                    st.lambda.clamp(l, h)
                } else if (st.lambda - l).abs() < (st.lambda - h).abs() {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
                member(&mut t, &a, j, idx, a.bus, l, h, at, col);
            }
        } else {
            a.emit(&mut t, |e, s| {
                if let Some(j) = vm(&g, &b, i) {
                    e.row.push((j, s))
                }
                e.column = scaled(&u, -s);
                if native.is_some()
                    && let Some(j) = actuator(&g, None, perm)
                {
                    e.column.push((j, s));
                } else {
                    e.recovery = [-s, 0.]
                }
            })
        }
    }
}
fn poi(
    g: Res<HostGrid>,
    mut b: ResMut<BorderTable>,
    p: Res<PortStampTable>,
    z: Res<HostState>,
    mut t: ResMut<EventTable>,
    q: Query<(Entity, &PoiRvcStarSpec, &PoiRvcStarState)>,
) {
    for (entity, a, st) in &q {
        let i = a.host_perm_s;
        let reg = st.rvc_mode == RemoteMode::Regulating;
        let port = BoxPort {
            entity,
            bus: a.orig_s,
            channel: "PoiRvc",
            branch: group(st.rvc_mode),
            m: st.rvc_lambda,
            x: z.v_m[i],
            set: a.v_set_pu,
            lo: a.lambda_min,
            hi: a.lambda_max,
        };
        if t.scalar_only {
            port.audit(&mut t);
            continue;
        }
        if reg {
            embed(&g, &mut b, &p, &z, i, st.kappa)
        }
        let (r, dl, _) = power(&g, &b, &p, &z, i, true);
        if reg {
            let begin = t.events.len();
            for (k, (u, v)) in a.units.iter().zip(&st.units).enumerate() {
                if u.alpha <= 0. {
                    continue;
                }
                let lo = (u.q_min_pu - u.q0_pu) / u.alpha;
                let hi = (u.q_max_pu - u.q0_pu) / u.alpha;
                let at = if v.is_unsat {
                    port.m.clamp(lo, hi)
                } else if v.q_gen_pu == u.q_min_pu {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
                let from = t.events.len();
                member(&mut t, &port, 0, k, u.orig_g, lo, hi, at, vec![]);
                for e in &mut t.events[from..] {
                    let sign = e.row[0].1;
                    let dq = if e.id.upper { -u.alpha } else { u.alpha };
                    let dlambda = -v.a_q_vec[1] * dq / st.a_q;
                    e.row = scaled(&r, -sign / st.a_q);
                    e.balance = Some((i, [0., -sign / st.a_q]));
                    e.h_lambda = -sign * dl / st.a_q;
                    e.correction = -sign * st.rq_eff / st.a_q;
                    e.column = vec![(i, dq * (v.a_q_vec[0] - st.kappa * v.a_q_vec[1]))];
                    e.direct -= sign * dlambda;
                    e.recovery = [dlambda, dq];
                }
            }
            // Every row of this group reads the same eliminated command.
            let sensitivities: Vec<_> = t.events[begin..]
                .iter()
                .map(|e| (e.id.clone(), e.recovery[0]))
                .collect();
            for e in &mut t.events[begin..] {
                let orientation = if e.release == e.id.upper { -1. } else { 1. };
                for (id, x) in &sensitivities {
                    if id != &e.id {
                        e.coupling.push((id.clone(), -orientation * x))
                    }
                }
            }
        }
        port.emit(&mut t, |e, s| {
            if reg {
                e.lift = Some(i);
                e.row = scaled(&r, -s / st.a_q);
                e.balance = Some((i, [0., -s / st.a_q]));
                e.h_lambda = -s * dl / st.a_q;
                e.correction = -s * st.rq_eff / st.a_q;
                if let Some(j) = vm(&g, &b, i) {
                    e.column.push((j, s))
                }
            } else if let Some(j) = vm(&g, &b, i) {
                e.row.push((j, s));
                e.recovery = [-s, 0.];
                for (u, v) in a.units.iter().zip(&st.units) {
                    let raw = u.q0_pu + u.alpha * st.rvc_lambda;
                    if raw >= u.q_min_pu && raw <= u.q_max_pu {
                        e.column.extend([
                            (i, -s * u.alpha * v.a_q_vec[0]),
                            (j, -s * u.alpha * v.a_q_vec[1]),
                        ])
                    }
                }
            }
        });
    }
}

// The interchange sensor reads the *parent* end of each branch. In a live
// child its direct parent-voltage derivative must survive elimination as H_p.
fn interchange(
    g: Res<HostGrid>,
    b: Res<BorderTable>,
    sens: Option<Res<SubdomainSensitivityTable>>,
    mut t: ResMut<EventTable>,
    q: Query<(
        Entity,
        &TieActiveInterchange,
        &TieActiveInterchangeState,
        Option<&flat_interchange::FlatControl>,
        Option<&PermIdx>,
    )>,
) {
    for (entity, ic, st, flat, perm) in &q {
        let Some(j) = actuator(&g, st.border_handle, perm) else {
            continue;
        };
        let mut row = vec![];
        let mut external = vec![];
        let mut add = |i: usize, d: [f64; 2]| {
            if let Some(i) = va(&g, i) {
                row.push((i, d[0]))
            }
            if let Some(v) = vm(&g, &b, i) {
                row.push((v, d[1]))
            }
        };
        let (x, set) = if let Some(f) = flat {
            if !t.scalar_only {
                for &(i, d) in &f.gradient {
                    add(i, d.map(|v| v / ic.gamma))
                }
            }
            f.measurement
        } else {
            let Some(s) = sens.as_ref() else { continue };
            if !t.scalar_only {
                for (r, line) in s.tie_lin.iter().enumerate() {
                    if ic.includes_tie(r, st.active_tie) {
                        add(s.tie_perm[r], line.j_sg[0].map(|v| -v));
                        for k in 0..2 {
                            external.push((1 + 2 * r + k, -line.j_ss_dir[0][k]))
                        }
                    }
                }
            }
            let (x, set, _) = ic.evaluate_measurement(&s.tie_lin, Some(st.active_tie));
            (x, set)
        };
        let port = BoxPort {
            entity,
            channel: "TieActiveInterchange",
            bus: ic.members[0].child_orig,
            branch: group(st.mode),
            m: st.lambda,
            x,
            set,
            lo: ic.lambda_min,
            hi: ic.lambda_max,
        };
        if t.scalar_only {
            port.audit(&mut t);
            continue;
        }
        let from = t.events.len();
        port.emit(&mut t, |e, s| {
            if e.release {
                e.row = scaled(&row, s);
                e.column.push((j, s));
                for m in &ic.members {
                    let i = g.orig_to_host_perm[m.child_orig];
                    let raw = m.alpha * st.lambda;
                    if let Some(i) = va(&g, i)
                        && raw >= m.dp_min_pu
                        && raw <= m.dp_max_pu
                    {
                        e.column.push((i, s * m.alpha));
                    }
                }
            } else {
                e.row.push((j, s));
                e.column.push((j, s * ic.gamma));
            }
        });
        let t = &mut *t;
        for e in &t.events[from..] {
            if e.release {
                let sign = if e.id.upper { 1. } else { -1. };
                t.tree
                    .external
                    .extend(external.iter().map(|&(i, x)| (e.id.clone(), i, sign * x)));
            }
        }
        for (k, m) in ic.members.iter().enumerate() {
            let i = g.orig_to_host_perm[m.child_orig];
            if m.alpha > 0.
                && let Some(i) = va(&g, i)
            {
                member(
                    t,
                    &port,
                    j,
                    k,
                    m.child_orig,
                    m.dp_min_pu / m.alpha,
                    m.dp_max_pu / m.alpha,
                    st.branch_lambda,
                    vec![(i, -m.alpha)],
                );
            }
        }
    }
}

fn cross(
    g: Res<HostGrid>,
    b: Res<BorderTable>,
    z: Res<HostState>,
    cfg: Res<QlimControlConfig>,
    mut t: ResMut<EventTable>,
    q: Query<(Entity, &CrossAreaControl, &CrossAreaControlState)>,
) {
    for (entity, c, st) in &q {
        let Some(h) = st.border_handle else { continue };
        let j = g.n_state() + h.0;
        BoxPort {
            entity,
            channel: "CrossAreaControl",
            bus: c.sensor_orig,
            branch: group(st.mode),
            m: st.lambda,
            x: z.v_m[c.sensor_perm],
            set: c.target_vm_pu,
            lo: c.lambda_min,
            hi: c.lambda_max,
        }
        .explicit(
            &mut t,
            j,
            vm(&g, &b, c.sensor_perm),
            cfg.gamma_scale * c.b_scale,
            &vec![],
        );
    }
}

// Cross-area member guards live next to their actuators. Their sensor is
// an incoming scalar, so H_c is empty and H_p is a direct scalar partial.
fn external(
    g: Res<HostGrid>,
    inbound: Res<SubdomainInboundFrame>,
    mut t: ResMut<EventTable>,
    q: Query<(Entity, &ExternalScalarActuator)>,
) {
    if t.scalar_only {
        return;
    }
    for (entity, act) in &q {
        let j = act.slot;
        // Interior breakpoints remain valid guards when the parent command
        // is pinned. Their oriented gaps then stay strictly negative.
        if inbound.scalar_enabled.get(j) != Some(&true) {
            continue;
        }
        let bounds = |m: &ExternalScalarMember| {
            (
                (m.q_min_pu - m.q0_pu) / m.q_alpha,
                (m.q_max_pu - m.q0_pu) / m.q_alpha,
            )
        };
        let (lo, hi) = act
            .members
            .iter()
            .filter(|m| m.q_alpha > 0.)
            .map(bounds)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), (a, b)| {
                (l.min(a), h.max(b))
            });
        let port = BoxPort {
            entity,
            channel: "CrossAreaControl",
            bus: 0,
            branch: Branch::Interior,
            m: inbound.scalar_lambda[j],
            x: 0.,
            set: 0.,
            lo,
            hi,
        };
        for (k, m) in act.members.iter().enumerate() {
            if m.q_alpha <= 0. || m.child_perm >= g.npq {
                continue;
            }
            let (a, b) = bounds(m);
            let t = &mut *t;
            let from = t.events.len();
            member(
                t,
                &port,
                0,
                k,
                m.child_orig,
                a,
                b,
                inbound.scalar_branch_lambda[j],
                vec![(g.n_active() + m.child_perm, -m.q_alpha)],
            );
            for e in &mut t.events[from..] {
                let (_, sign) = e.row.pop().unwrap();
                t.tree
                    .external
                    .push((e.id.clone(), 1 + 2 * inbound.parent_v.len() + j, sign));
            }
        }
    }
}
