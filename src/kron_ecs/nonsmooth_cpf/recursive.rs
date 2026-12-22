//! Live GFEM interfaces. Column zero stores -A^-1 R. Every other scratch
//! column stores +A^-1 [B, G, E], hence the minus signs on back substitution.
use super::*;
use bevy_app::App;
use bevy_ecs::prelude::*;
use std::sync::Arc;
use subdomain::SubdomainCondenseScratch as Scratch;

#[derive(Clone, Default)]
pub(crate) struct ArcRow {
    pub row: Sparse,
    pub value: f64,
    pub correction: f64,
    pub loading: f64,
}

#[derive(Clone, Default)]
pub(crate) struct Tree {
    pub path: Vec<u64>,
    pub(super) offset: usize,
    size: usize,
    plane: Option<Arc<CpfPortMode>>,
    saved_release: Option<bool>,
    pub arc: ArcRow,
    // Direct event partials in incoming interface coordinates (scratch columns).
    pub external: Vec<(EventId, usize, f64)>,
}
impl Tree {
    pub fn plane_for_children(&self, cpf: Option<&CpfBorderState>) -> Option<Arc<CpfPortMode>> {
        match cpf.map(|c| &c.mode) {
            None => self.plane.clone(),
            Some(CpfPortMode::FixedLoading | CpfPortMode::Tangent { prev_tangent: None }) => None,
            Some(mode) => Some(Arc::new(mode.clone())),
        }
    }
    pub fn reset(&mut self) {
        self.arc = ArcRow::default();
        self.external.clear();
    }
}

pub(crate) fn install<S: Solve + Default + Send + Sync + 'static>(app: &mut App) {
    app.add_systems(
        SolverPre,
        publish::<S>
            .after(events::publish_local)
            .after(PreSet::EmitDynamicBuses)
            .before(PreSet::EmitOuterBorders)
            .run_if(events::enabled),
    );
}

fn children<S: Solve + Default + Send + Sync + 'static>(
    h: &mut KronHost<S>,
    mut f: impl FnMut(u64, &mut KronHost<S>),
) {
    let w = h.world_mut();
    let mut q = w
        .query_filtered::<(&ElementId, &mut SubdomainHost<S>), Without<FrozenExternalEquivalent>>();
    let mut list: Vec<_> = q.iter_mut(w).collect();
    list.sort_by_key(|(id, _)| id.0);
    for (id, mut sub) in list {
        f(id.0, &mut sub.child)
    }
}

pub(crate) fn begin<S: Solve + Default + Send + Sync + 'static>(h: &mut KronHost<S>) {
    fn visit<S: Solve + Default + Send + Sync + 'static>(
        h: &mut KronHost<S>,
        path: &mut Vec<u64>,
        offset: usize,
    ) -> usize {
        let mut next = offset + h.grid().n_orig_buses;
        children(h, |id, c| {
            path.push(id);
            next = visit(c, path, next);
            path.pop();
        });
        let saved = h
            .world()
            .get_resource::<QlimControlConfig>()
            .map(|c| c.allow_pv_release);
        let mut t = h.world_mut().resource_mut::<EventTable>();
        t.tree.saved_release = saved;
        t.active = true;
        t.tree.path.clone_from(path);
        t.tree.offset = offset;
        t.tree.size = next - offset;
        next
    }
    visit(h, &mut vec![], 0);
}

pub(crate) fn end<S: Solve + Default + Send + Sync + 'static>(h: &mut KronHost<S>) {
    children(h, |_, c| end(c));
    let saved = std::mem::take(&mut *h.world_mut().resource_mut::<EventTable>())
        .tree
        .saved_release;
    if let Some(mut cfg) = h.world_mut().get_resource_mut::<QlimControlConfig>() {
        cfg.purpose = EvaluationPurpose::BaseSolve;
        if let Some(saved) = saved {
            cfg.allow_pv_release = saved;
        }
    }
}

pub(crate) fn sync(parent: &EventTable, plane: Option<Arc<CpfPortMode>>, child: &mut EventTable) {
    child.active = true;
    child.scalar_only = parent.scalar_only;
    child.selected.clear();
    child.selected.extend(
        parent
            .selected
            .iter()
            .filter(|(id, _)| id.path.starts_with(&child.tree.path))
            .cloned(),
    );
    child.locate = parent
        .locate
        .as_ref()
        .filter(|id| id.path.starts_with(&child.tree.path))
        .cloned();
    child.tree.plane = plane;
}

pub(in crate::kron_ecs) fn stamp_columns(t: &EventTable, s: &mut Scratch) {
    let n = s.sol_x.n_rows();
    let first = s.sol_x.n_cols() - t.selected.len();
    for (k, (id, _)) in t.selected.iter().enumerate() {
        if let Some(e) = t.get(id) {
            for &(i, x) in &e.column {
                if i < n {
                    s.sol_x.col_mut(first + k)[i] += x
                } else {
                    s.sol_u.col_mut(first + k)[i - n] += x
                }
            }
        }
    }
}

pub(crate) fn purpose<S: Solve + Default + Send + Sync + 'static>(
    h: &mut KronHost<S>,
    purpose: EvaluationPurpose,
) {
    if let Some(mut cfg) = h.world_mut().get_resource_mut::<QlimControlConfig>() {
        cfg.purpose = purpose;
    }
    if size(h).is_some() {
        let w = h.world_mut();
        for mut sub in w
            .query_filtered::<&mut SubdomainHost<S>, Without<FrozenExternalEquivalent>>()
            .iter_mut(w)
        {
            self::purpose(&mut sub.child, purpose);
        }
    }
}

pub(crate) fn set_direction<S: Solve + Default + Send + Sync + 'static>(
    h: &mut KronHost<S>,
    es: &[ConstraintEvent],
    eta: &[f64],
) {
    let t = &mut *h.world_mut().resource_mut::<EventTable>();
    t.eta = t
        .selected
        .iter()
        .map(|(id, _)| eta[es.iter().position(|e| &e.id == id).unwrap()])
        .collect();
    t.recovery = es
        .iter()
        .zip(eta)
        .filter(|(e, u)| e.id.path == t.tree.path && **u != 0.)
        .map(|(e, u)| (e.id.clone(), e.recovery.map(|x| x * u)))
        .collect();
    children(h, |_, c| set_direction(c, es, eta));
}

pub(in crate::kron_ecs) fn recover_eta(t: &EventTable, s: &mut Scratch) {
    let first = s.sol_x.n_cols() - t.eta.len();
    for (j, &u) in t.eta.iter().enumerate() {
        for (x, v) in s.recovered_dx.iter_mut().zip(s.sol_x.col(first + j)) {
            *x -= v * u
        }
        for (x, v) in s.recovered_du.iter_mut().zip(s.sol_u.col(first + j)) {
            *x -= v * u
        }
    }
}

fn voltage_cols(g: &HostGrid, b: &BorderTable, i: usize) -> [Option<usize>; 2] {
    [(i < g.n_active()).then_some(i), events::vm(g, b, i)]
}

struct Projection<'a> {
    s: &'a Scratch,
    // (column of A^-1 B, parent coordinate)
    inputs: Vec<(usize, usize)>,
}
impl Projection<'_> {
    fn dot(&self, row: &Sparse, col: usize) -> f64 {
        let n = self.s.sol_x.n_rows();
        row.iter()
            .map(|&(i, x)| {
                x * if i < n {
                    self.s.sol_x.col(col)[i]
                } else {
                    self.s.sol_u.col(col)[i - n]
                }
            })
            .sum()
    }
    // H_p - H_c A^-1 B, H_lambda - H_c A^-1 G, r_h - H_c A^-1 R.
    fn row(&self, row: &Sparse, out: &mut Sparse, loading: &mut f64, correction: &mut f64) {
        *correction += self.dot(row, 0);
        if self.s.has_dalpha {
            *loading -= self.dot(row, self.s.alpha_col)
        }
        for &(col, j) in &self.inputs {
            out.push((j, -self.dot(row, col)));
        }
    }
}

// The continuation plane is another affine row. Eliminate it in exactly
// the same coordinates as the event rows, without an additional solve.
fn arc_row(t: &Tree, g: &HostGrid, b: &BorderTable, z: &HostState) -> ArcRow {
    let mut arc = t.arc.clone();
    let (a, p) = match t.plane.as_deref() {
        Some(CpfPortMode::Tangent {
            prev_tangent: Some(a),
        }) => (a, None),
        Some(CpfPortMode::Corrector { tangent, pred }) => (tangent, Some(pred)),
        _ => return arc,
    };
    for (i, &orig) in g.perm_to_orig.iter().enumerate() {
        let j = t.offset + orig;
        if j >= a.va.len() {
            continue;
        }
        for (col, x) in voltage_cols(g, b, i).into_iter().zip([a.va[j], a.vm[j]]) {
            if let Some(col) = col {
                arc.row.push((col, x))
            }
        }
        if let Some(p) = p {
            arc.value += a.va[j] * (z.v_a[i] - p.va[j]) + a.vm[j] * (z.v_m[i] - p.vm[j]);
        }
    }
    arc
}

fn publish<S: Solve + Default + Send + Sync + 'static>(
    grid: Res<HostGrid>,
    b: Res<BorderTable>,
    ports: Res<PortStampTable>,
    mut parent: ResMut<EventTable>,
    q: Query<(&ElementId, &TieLinePorts, &SubdomainHost<S>), Without<FrozenExternalEquivalent>>,
) {
    let parent = &mut *parent;
    for (eid, ties, sub) in &q {
        let c = &sub.child;
        let w = c.world();
        if w.resource::<SubdomainCondensedFrame>().status == SubdomainStatus::IslandedBlackout {
            continue;
        }
        let t = w.resource::<EventTable>();
        parent.kkt = parent.kkt.max(t.kkt);
        parent.faces.extend_from_slice(&t.faces);
        let s = w.resource::<Scratch>();
        let cb = w.resource::<BorderTable>();
        let mut inputs = Vec::new();
        for tie in &ties.ties {
            if !tie.in_service {
                continue;
            }
            for (k, j) in voltage_cols(&grid, &b, tie.parent_perm)
                .into_iter()
                .enumerate()
            {
                if let Some(j) = j {
                    inputs.push((1 + 2 * tie.slot + k, j))
                }
            }
        }
        for (j, port) in b.ports().iter().enumerate() {
            if let Some((id, slot)) = port.scalar_link
                && eid.0 == id
                && slot < s.n_scalars
            {
                inputs.push((1 + 2 * s.n_ties + slot, grid.n_state() + j));
            }
        }
        let proj = Projection { s, inputs };
        let arc = arc_row(&t.tree, c.grid(), cb, c.state());
        let a = &mut parent.tree.arc;
        a.value += arc.value;
        a.correction += arc.correction;
        a.loading += arc.loading;
        proj.row(&arc.row, &mut a.row, &mut a.loading, &mut a.correction);
        if parent.scalar_only {
            continue;
        }
        let first = s.sol_x.n_cols() - t.selected.len();
        let sens = w.resource::<SubdomainSensitivityTable>();
        // Local power sensors already include the diagonal port stamp. Add
        // remote tie and scalar derivatives, which are outside that stamp.
        let frame = w.resource::<SubdomainCondensedFrame>();
        for local in &mut parent.events {
            let Some((p, [hp, hq])) = local.balance else {
                continue;
            };
            for tie in &ties.ties {
                if !tie.in_service || tie.parent_perm != p {
                    continue;
                }
                for &(col, j) in &proj.inputs {
                    let [dp, dq] = if col <= 2 * s.n_ties {
                        let r = (col - 1) / 2;
                        if ties.ties[r].parent_perm == p {
                            continue;
                        }
                        let block = frame.dj_ties[tie.slot * s.n_ties + r];
                        block.map(|row| row[(col - 1) % 2])
                    } else {
                        frame.u_scalar[tie.slot * s.n_scalars + col - 1 - 2 * s.n_ties]
                    };
                    local.row.push((j, hp * dp + hq * dq));
                }
            }
        }
        for event in &t.events {
            let mut e = event.clone();
            e.row.clear();
            e.column.clear();
            proj.row(&event.row, &mut e.row, &mut e.h_lambda, &mut e.correction);
            if let Some((bus, [hp, hq])) = e.balance.take() {
                for &(col, j) in &proj.inputs {
                    if col <= 2 * s.n_ties {
                        let r = (col - 1) / 2;
                        if sens.tie_perm[r] == bus {
                            let block = sens.tie_lin[r].j_gs;
                            e.row.push((
                                j,
                                hp * block[0][(col - 1) % 2] + hq * block[1][(col - 1) % 2],
                            ));
                        }
                    } else {
                        for &(slot, i, dp, dq) in &sens.scalar_bus_sens {
                            if i == bus && col == 1 + 2 * s.n_ties + slot {
                                e.row.push((j, hp * dp + hq * dq))
                            }
                        }
                    }
                }
            }
            for (id, col, x) in &t.tree.external {
                if id == &e.id
                    && let Some(&(_, j)) = proj.inputs.iter().find(|(i, _)| i == col)
                {
                    e.row.push((j, *x));
                }
            }
            // L_eff = L + H_c A^-1 E, including all off-diagonals.
            for (k, (id, _)) in t.selected.iter().enumerate() {
                let v = proj.dot(&event.row, first + k);
                if id == &e.id {
                    e.direct += v
                } else {
                    e.coupling.push((id.clone(), v))
                }
            }
            // E_eff = E_p - C A^-1 E. C is the physical tie power Jacobian.
            if let Some(k) = t.selected.iter().position(|(id, _)| id == &e.id) {
                for tie in &ties.ties {
                    if !tie.in_service {
                        continue;
                    }
                    let i = tie.parent_perm;
                    let child = sens.tie_perm[tie.slot];
                    let dv = voltage_cols(c.grid(), cb, child).map(|col| {
                        col.map_or(0., |j| {
                            let n = s.sol_x.n_rows();
                            if j < n {
                                s.sol_x.col(first + k)[j]
                            } else {
                                s.sol_u.col(first + k)[j - n]
                            }
                        })
                    });
                    let [dp, dq] = math::mat2_vec(sens.tie_lin[tie.slot].j_sg, dv);
                    for local in &mut parent.events {
                        if let Some((p, [hp, hq])) = local.balance
                            && p == i
                        {
                            local.coupling.push((e.id.clone(), hp * dp + hq * dq));
                        }
                    }
                    let kappa = ports.get_by_host(i).map_or(0., |p| p.kappa);
                    if i < grid.n_active() {
                        e.column.push((i, -dp + kappa * dq))
                    } else if let Some(j) =
                        b.ports().iter().position(|p| p.active_balance == Some(i))
                    {
                        e.column.push((grid.n_state() + j, -dp));
                    }
                    if let Some(j) = events::vm(&grid, &b, i)
                        && (j < grid.n_state() || !b.ports()[j - grid.n_state()].voltage_pin)
                    {
                        e.column.push((j, -dq))
                    }
                }
            }
            parent.register(e);
        }
    }
}

// Bus layout is depth-first by subdomain ID, with original local order
// within each domain. Frozen equivalents have no internal coordinates.
fn visit_coords<S: Solve + Default + Send + Sync + 'static>(
    h: &KronHost<S>,
    f: &mut impl FnMut(usize, &KronHost<S>),
) {
    cpf_adapter::for_each_comp::<SubdomainHost<S>>(h.world(), |sub| {
        let c = &sub.child;
        let t = c.world().resource::<EventTable>();
        if t.active && t.tree.offset > 0 {
            f(t.tree.offset, c);
            visit_coords(c, f);
        }
    });
}
fn size<S: Solve + Default + Send + Sync + 'static>(h: &KronHost<S>) -> Option<usize> {
    let t = h.world().resource::<EventTable>();
    (t.active && t.tree.size > h.grid().n_orig_buses).then_some(t.tree.size)
}
pub(crate) fn extend_coords<S: Solve + Default + Send + Sync + 'static>(
    h: &KronHost<S>,
    z: &mut Plane,
) {
    let Some(n) = size(h) else { return };
    z.va.resize(n, 0.);
    z.vm.resize(n, 0.);
    visit_coords(h, &mut |o, c| {
        for (i, &j) in c.grid().perm_to_orig.iter().enumerate() {
            z.va[o + j] = c.state().v_a[i];
            z.vm[o + j] = c.state().v_m[i];
        }
    });
}
pub(crate) fn extend_voltages<S: Solve + Default + Send + Sync + 'static>(
    h: &KronHost<S>,
    v: &mut DVector<num_complex::Complex64>,
) {
    let Some(n) = size(h) else { return };
    v.resize_vertically_mut(n, Default::default());
    visit_coords(h, &mut |o, c| {
        for (i, &j) in c.grid().perm_to_orig.iter().enumerate() {
            v[o + j] = c.state().v[i];
        }
    });
}
pub(crate) fn extend_tangent<S: Solve + Default + Send + Sync + 'static>(
    h: &mut KronHost<S>,
    z: &mut Plane,
) {
    let Some(n) = size(h) else { return };
    h.recover_descendants(1., SolveMode::Tangent);
    z.va.resize(n, 0.);
    z.vm.resize(n, 0.);
    visit_coords(h, &mut |o, c| {
        let b = c.world().resource::<BorderTable>();
        for (i, &j) in c.grid().perm_to_orig.iter().enumerate() {
            (z.va[o + j], z.vm[o + j]) = host_bus_increment(c.grid(), b, c.state(), i);
        }
    });
}
