//! Pure-math Inward-Kron 1-port plant condensation & recovery operators.
//!
//! Operates on contiguous [`PlantUnitSpec`] / [`PlantPortSpec`] arrays with cached complex
//! voltages (`v_g`, `inv_vm`) to eliminate redundant trig evaluations, and accumulates per-port
//! stiffness/residual patches strictly on active ports (`O(|ports|)` instead of `O(n_host)`).

use num_complex::Complex64;

use crate::qlim::kernels::{LocalPvMode, RemoteMode};

use super::mesh::{PlantPortSpec, PlantUnitSpec, UnitControlKind};

const MIN_PIVOT: f64 = 1e-14;

/// Per-unit runtime state and cached 2x2 back-substitution factors.
#[derive(Clone, Copy, Debug)]
pub struct PlantUnitState {
    pub v_a: f64,
    pub v_m: f64,
    pub v_g: Complex64,
    pub inv_vm: f64,
    /// Active mode for `TerminalQlim` units (`Pv / QMax / QMin`).
    pub terminal_mode: LocalPvMode,
    /// True if this `PoiRvcMember` is currently on its linear ramp (receiving `alpha * d_lambda`).
    pub is_unsat_rvc: bool,
    /// Cached generator reactive output (p.u.) for reporting.
    pub q_gen_pu: f64,
    /// Back-substitution matrix `L_gs = J_gg^{-1} * J_gs`.
    pub l_gs: [[f64; 2]; 2],
    /// Back-substitution vector `J_gg^{-1} * F_g`.
    pub inv_fg: [f64; 2],
    /// Back-substitution sensitivity `J_gg^{-1} * e_2` (for `PoiRvcMember`).
    pub inv_e2: [f64; 2],
    /// Port sensitivity `[a_P, a_Q] = J_sg * J_gg^{-1} * e_2` (for `PoiRvcMember`).
    pub a_q_vec: [f64; 2],
}

impl PlantUnitState {
    pub fn from_spec(spec: &PlantUnitSpec) -> Self {
        let v_a = spec.v_init.arg();
        let v_m = match spec.kind {
            UnitControlKind::TerminalQlim => spec.v_set_pu,
            UnitControlKind::PoiRvcMember { .. } => spec.v_init.norm().max(0.1),
        };
        let v_g = Complex64::from_polar(v_m, v_a);
        Self {
            v_a,
            v_m,
            v_g,
            inv_vm: 1.0 / v_m,
            terminal_mode: LocalPvMode::Pv,
            is_unsat_rvc: false,
            q_gen_pu: 0.0,
            l_gs: [[0.0; 2]; 2],
            inv_fg: [0.0; 2],
            inv_e2: [0.0; 2],
            a_q_vec: [0.0; 2],
        }
    }

    #[inline]
    pub fn apply_step(&mut self, dva: f64, dvm: f64) {
        self.v_a += dva;
        self.v_m += dvm;
        self.v_g = Complex64::from_polar(self.v_m, self.v_a);
        self.inv_vm = 1.0 / self.v_m;
    }

    #[inline]
    pub fn snap_vm(&mut self, vm: f64) {
        self.v_m = vm;
        self.v_g = Complex64::from_polar(vm, self.v_a);
        self.inv_vm = 1.0 / vm;
    }
}

/// Per-port accumulated Inward-Kron stamp and POI-RVC controller state (`len == PlantMesh::ports.len()`).
#[derive(Clone, Copy, Debug)]
pub struct PlantPortState {
    /// Accumulated complex power flowing OUT of host POI `s` INTO all attached plant units.
    pub s_port: Complex64,
    /// Accumulated condensed `2 x 2` diagonal tangent stiffness `ΔJ_ss`.
    pub dj: [[f64; 2]; 2],
    /// Accumulated condensed `2 x 1` residual shift `ΔF_s`.
    pub df: [f64; 2],
    /// Active POI-RVC control mode (`Regulating / AtMin / AtMax`).
    pub rvc_mode: RemoteMode,
    /// Shared group scalar `lambda` for `PoiRvc` stars (1..m units).
    pub rvc_lambda: f64,
    /// Total POI port sensitivity `[a_P, a_Q] = sum_{i in unsat} alpha_i * a_q_vec_i`.
    pub a_p: f64,
    pub a_q: f64,
    /// Zero-fill-in row-`P_s` elimination factor `kappa = a_P / a_Q` (`0.0` when not regulating).
    pub kappa: f64,
    /// Cached effective reactive residual `r_Q_eff = F_{Q_s} + df[1]` for `d_lambda` recovery.
    pub rq_eff: f64,
    /// Recovered `d_lambda` for the current Newton step (`0.0` when saturated or no PoiRvc).
    pub d_lambda: f64,
}

impl PlantPortState {
    pub fn from_spec(port: &PlantPortSpec) -> Self {
        let rvc_mode = match port.poi_rvc {
            Some(rvc) if rvc.lambda_min >= rvc.lambda_max => RemoteMode::AtMax,
            _ => RemoteMode::Regulating,
        };
        let rvc_lambda = match port.poi_rvc {
            Some(rvc) => 0.0_f64.clamp(rvc.lambda_min, rvc.lambda_max),
            None => 0.0,
        };
        Self {
            s_port: Complex64::new(0.0, 0.0),
            dj: [[0.0; 2]; 2],
            df: [0.0; 2],
            rvc_mode,
            rvc_lambda,
            a_p: 0.0,
            a_q: 0.0,
            kappa: 0.0,
            rq_eff: 0.0,
            d_lambda: 0.0,
        }
    }
}

/// Box-MCP classification from raw scalar bounds.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn classify_box_mcp(
    q_gen: f64,
    v_mag: f64,
    v_set_pu: f64,
    q_min_pu: f64,
    q_max_pu: f64,
    gamma: f64,
    prev_mode: LocalPvMode,
    allow_release: bool,
) -> LocalPvMode {
    let a = q_gen - q_max_pu;
    let b = gamma * (v_mag - v_set_pu);
    let c = q_gen - q_min_pu;
    let candidate = if b <= a {
        LocalPvMode::QMax
    } else if b >= c {
        LocalPvMode::QMin
    } else {
        LocalPvMode::Pv
    };
    if !allow_release && prev_mode != LocalPvMode::Pv && candidate == LocalPvMode::Pv {
        prev_mode
    } else {
        candidate
    }
}

/// Box-MCP classification for a POI-RVC star controller (`lambda` vs `[lambda_min, lambda_max]`).
#[inline]
pub(crate) fn classify_poi_rvc(
    lam: f64,
    v_mag: f64,
    v_set_pu: f64,
    lambda_min: f64,
    lambda_max: f64,
    gamma: f64,
    prev_mode: RemoteMode,
    allow_release: bool,
) -> RemoteMode {
    if lambda_min >= lambda_max {
        return RemoteMode::AtMax;
    }
    let a = lam - lambda_max;
    let b = gamma * (v_mag - v_set_pu);
    let c = lam - lambda_min;
    let candidate = if b <= a {
        RemoteMode::AtMax
    } else if b >= c {
        RemoteMode::AtMin
    } else {
        RemoteMode::Regulating
    };
    if !allow_release && prev_mode != RemoteMode::Regulating && candidate == RemoteMode::Regulating
    {
        prev_mode
    } else {
        candidate
    }
}

/// Evaluate and condense ALL units attached to one [`PlantPortSpec`] into `port_st` in one pass.
///
/// Returns `(max_unit_eq_residual, max_unit_inactive_kkt_violation)`.
#[allow(clippy::too_many_arguments)]
pub fn eval_and_condense_port(
    port: &PlantPortSpec,
    units: &[PlantUnitSpec],
    unit_states: &mut [PlantUnitState],
    port_st: &mut PlantPortState,
    v_s: Complex64,
    vm_s: f64,
    inv_vs: f64,
    classify_terminal_qlim: bool,
    enforce_qlim_check: bool,
    allow_release: bool,
    gamma_scale: f64,
) -> (f64, f64) {
    port_st.s_port = Complex64::new(0.0, 0.0);
    port_st.dj = [[0.0; 2]; 2];
    port_st.df = [0.0; 2];
    port_st.a_p = 0.0;
    port_st.a_q = 0.0;
    port_st.kappa = 0.0;

    let vm_s_sq = vm_s * vm_s;
    let mut norm_eq = 0.0_f64;
    let mut norm_inact = 0.0_f64;
    let mut any_unsat_rvc = false;
    let lam = port_st.rvc_lambda;
    let rvc_regulating = port.poi_rvc.is_some() && port_st.rvc_mode == RemoteMode::Regulating;

    for idx in port.unit_range.clone() {
        let spec = &units[idx];
        let st = &mut unit_states[idx];
        let mut c_gg = Complex64::new(st.v_m * st.v_m, 0.0) * spec.y_gg.conj();
        let mut c_gs = st.v_g * (spec.y_gs * v_s).conj();
        let mut s_g = c_gg + c_gs;

        match spec.kind {
            UnitControlKind::TerminalQlim => {
                let mut q_gen = s_g.im - spec.q_fixed_pu;
                if classify_terminal_qlim {
                    let gamma = gamma_scale * spec.b_scale;
                    let new_mode = classify_box_mcp(
                        q_gen,
                        st.v_m,
                        spec.v_set_pu,
                        spec.q_min_pu,
                        spec.q_max_pu,
                        gamma,
                        st.terminal_mode,
                        allow_release,
                    );
                    if new_mode == LocalPvMode::Pv && st.terminal_mode != LocalPvMode::Pv {
                        st.snap_vm(spec.v_set_pu);
                        c_gg = Complex64::new(st.v_m * st.v_m, 0.0) * spec.y_gg.conj();
                        c_gs = st.v_g * (spec.y_gs * v_s).conj();
                        s_g = c_gg + c_gs;
                        q_gen = s_g.im - spec.q_fixed_pu;
                    }
                    st.terminal_mode = new_mode;
                }
                st.q_gen_pu = q_gen;
                st.is_unsat_rvc = false;
                st.inv_e2 = [0.0, 0.0];
                st.a_q_vec = [0.0, 0.0];

                let c_ss = Complex64::new(vm_s_sq, 0.0) * spec.y_ss.conj();
                let c_sg = v_s * (spec.y_sg * st.v_g).conj();
                let s_p = c_ss + c_sg;
                port_st.s_port += s_p;

                let inv_vg = st.inv_vm;
                let j_gs = [
                    [c_gs.im, c_gs.re * inv_vs],
                    [-c_gs.re, c_gs.im * inv_vs],
                ];
                let j_sg = [
                    [c_sg.im, c_sg.re * inv_vg],
                    [-c_sg.re, c_sg.im * inv_vg],
                ];
                let j_ss_dir = [
                    [-c_sg.im, (s_p.re + c_ss.re) * inv_vs],
                    [c_sg.re, (s_p.im + c_ss.im) * inv_vs],
                ];
                let f_p = s_g.re - spec.p_spec_pu;

                if st.terminal_mode == LocalPvMode::Pv {
                    let j_pp = -c_gs.im;
                    let inv_pp = if j_pp.abs() > MIN_PIVOT {
                        1.0 / j_pp
                    } else {
                        1.0 / MIN_PIVOT.copysign(if j_pp == 0.0 { 1.0 } else { j_pp })
                    };
                    let l00 = inv_pp * j_gs[0][0];
                    let l01 = inv_pp * j_gs[0][1];
                    let if0 = inv_pp * f_p;
                    st.l_gs = [[l00, l01], [0.0, 0.0]];
                    st.inv_fg = [if0, 0.0];
                    port_st.df[0] -= j_sg[0][0] * if0;
                    port_st.df[1] -= j_sg[1][0] * if0;
                    port_st.dj[0][0] += j_ss_dir[0][0] - j_sg[0][0] * l00;
                    port_st.dj[0][1] += j_ss_dir[0][1] - j_sg[0][0] * l01;
                    port_st.dj[1][0] += j_ss_dir[1][0] - j_sg[1][0] * l00;
                    port_st.dj[1][1] += j_ss_dir[1][1] - j_sg[1][0] * l01;
                    norm_eq = norm_eq.max(f_p.abs().max((st.v_m - spec.v_set_pu).abs()));
                    if enforce_qlim_check {
                        norm_inact = norm_inact
                            .max(q_gen - spec.q_max_pu)
                            .max(spec.q_min_pu - q_gen);
                    }
                } else {
                    let q_lim = if st.terminal_mode == LocalPvMode::QMax {
                        spec.q_max_pu
                    } else {
                        spec.q_min_pu
                    };
                    let f_q = q_gen - q_lim;
                    let j_gg = [
                        [-c_gs.im, (s_g.re + c_gg.re) * inv_vg],
                        [c_gs.re, (s_g.im + c_gg.im) * inv_vg],
                    ];
                    let inv_gg = invert_2x2(j_gg);
                    st.inv_fg = mat2_vec(inv_gg, [f_p, f_q]);
                    st.l_gs = mat2_mul(inv_gg, j_gs);
                    let df_neg = mat2_vec(j_sg, st.inv_fg);
                    port_st.df[0] -= df_neg[0];
                    port_st.df[1] -= df_neg[1];
                    let sub = mat2_mul(j_sg, st.l_gs);
                    port_st.dj[0][0] += j_ss_dir[0][0] - sub[0][0];
                    port_st.dj[0][1] += j_ss_dir[0][1] - sub[0][1];
                    port_st.dj[1][0] += j_ss_dir[1][0] - sub[1][0];
                    port_st.dj[1][1] += j_ss_dir[1][1] - sub[1][1];
                    norm_eq = norm_eq.max(f_p.abs().max(f_q.abs()));
                }
            }
            UnitControlKind::PoiRvcMember { alpha, .. } => {
                let q_target = spec.q_at_lambda(lam);
                st.q_gen_pu = q_target;

                let c_ss = Complex64::new(vm_s_sq, 0.0) * spec.y_ss.conj();
                let c_sg = v_s * (spec.y_sg * st.v_g).conj();
                let s_p = c_ss + c_sg;
                port_st.s_port += s_p;

                let inv_vg = st.inv_vm;
                let j_gg = [
                    [-c_gs.im, (s_g.re + c_gg.re) * inv_vg],
                    [c_gs.re, (s_g.im + c_gg.im) * inv_vg],
                ];
                let j_gs = [
                    [c_gs.im, c_gs.re * inv_vs],
                    [-c_gs.re, c_gs.im * inv_vs],
                ];
                let j_sg = [
                    [c_sg.im, c_sg.re * inv_vg],
                    [-c_sg.re, c_sg.im * inv_vg],
                ];
                let j_ss_dir = [
                    [-c_sg.im, (s_p.re + c_ss.re) * inv_vs],
                    [c_sg.re, (s_p.im + c_ss.im) * inv_vs],
                ];

                let f_p = s_g.re - spec.p_spec_pu;
                let f_q = (s_g.im - spec.q_fixed_pu) - q_target;
                let inv_gg = invert_2x2(j_gg);
                st.inv_fg = mat2_vec(inv_gg, [f_p, f_q]);
                st.l_gs = mat2_mul(inv_gg, j_gs);
                st.inv_e2 = [inv_gg[0][1], inv_gg[1][1]];
                st.a_q_vec = mat2_vec(j_sg, st.inv_e2);

                let df_neg = mat2_vec(j_sg, st.inv_fg);
                port_st.df[0] -= df_neg[0];
                port_st.df[1] -= df_neg[1];
                let sub = mat2_mul(j_sg, st.l_gs);
                port_st.dj[0][0] += j_ss_dir[0][0] - sub[0][0];
                port_st.dj[0][1] += j_ss_dir[0][1] - sub[0][1];
                port_st.dj[1][0] += j_ss_dir[1][0] - sub[1][0];
                port_st.dj[1][1] += j_ss_dir[1][1] - sub[1][1];

                if rvc_regulating && spec.is_unsaturated(lam, 1e-12) {
                    st.is_unsat_rvc = true;
                    port_st.a_p += alpha * st.a_q_vec[0];
                    port_st.a_q += alpha * st.a_q_vec[1];
                    any_unsat_rvc = true;
                } else {
                    st.is_unsat_rvc = false;
                }
                norm_eq = norm_eq.max(f_p.abs().max(f_q.abs()));
            }
        }
    }

    // Inward one-sided Clarke derivative when re-entering POI regulation from an endpoint.
    if rvc_regulating && !any_unsat_rvc {
        for idx in port.unit_range.clone() {
            let spec = &units[idx];
            if let UnitControlKind::PoiRvcMember { alpha, q0_pu } = spec.kind {
                let raw = q0_pu + alpha * lam;
                if raw >= spec.q_min_pu - 1e-9 && raw <= spec.q_max_pu + 1e-9 {
                    let st = &mut unit_states[idx];
                    st.is_unsat_rvc = true;
                    port_st.a_p += alpha * st.a_q_vec[0];
                    port_st.a_q += alpha * st.a_q_vec[1];
                }
            }
        }
    }

    if rvc_regulating && port_st.a_q.abs() > MIN_PIVOT {
        port_st.kappa = port_st.a_p / port_st.a_q;
    }

    (norm_eq, norm_inact)
}

/// Compute internal unit step `(dva_g, dvm_g)` from host port increment `(dva_s, dvm_s)`
/// and unit reactive increment `dq_g`.
#[inline]
pub fn backsolve_unit_step(
    st: &PlantUnitState,
    dva_s: f64,
    dvm_s: f64,
    dq_g: f64,
) -> (f64, f64) {
    let dva_g = -(st.inv_fg[0] + st.l_gs[0][0] * dva_s + st.l_gs[0][1] * dvm_s) + st.inv_e2[0] * dq_g;
    let dvm_g = -(st.inv_fg[1] + st.l_gs[1][0] * dva_s + st.l_gs[1][1] * dvm_s) + st.inv_e2[1] * dq_g;
    (dva_g, dvm_g)
}

#[inline]
fn invert_2x2(m: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let inv_det = if det.abs() > MIN_PIVOT {
        1.0 / det
    } else {
        1.0 / MIN_PIVOT.copysign(if det == 0.0 { 1.0 } else { det })
    };
    [
        [m[1][1] * inv_det, -m[0][1] * inv_det],
        [-m[1][0] * inv_det, m[0][0] * inv_det],
    ]
}

#[inline]
fn mat2_vec(m: [[f64; 2]; 2], v: [f64; 2]) -> [f64; 2] {
    [
        m[0][0] * v[0] + m[0][1] * v[1],
        m[1][0] * v[0] + m[1][1] * v[1],
    ]
}

#[inline]
fn mat2_mul(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}
