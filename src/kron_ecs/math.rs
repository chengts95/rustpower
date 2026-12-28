//! Shared pure-math building blocks for `kron_ecs` small meshes and subdomains.
//!
//! Single source of truth for:
//! - 2-port complex admittance power & `2 x 2` Jacobian blocks (shared by `TerminalPlant`,
//!   `PoiRvcStar`, and `VppTieLine`);
//! - Box-MCP active-set classification;
//! - Conjugate-mirror `Q`-row pair kernel (`row_q_pair`);
//! - `2 x 2` linear algebra and column-major multi-RHS dense slice view (`DenseCols`).

use num_complex::Complex64;

use crate::qlim::kernels::{LocalPvMode, RemoteMode};

/// Minimum pivot magnitude guarded against division by zero in `2 x 2` local condensation.
pub const MIN_PIVOT: f64 = 1e-14;

/// Complete 2-port complex admittance matrix between internal/child bus `g` and host/parent bus `s`:
/// `[I_g; I_s] = [y_gg, y_gs; y_sg, y_ss] * [V_g; V_s]`.
#[derive(Clone, Copy, Debug, Default)]
pub struct TwoPortAdmittance {
    pub y_gg: Complex64,
    pub y_gs: Complex64,
    pub y_sg: Complex64,
    pub y_ss: Complex64,
}

/// Exact power flows and `2 x 2` polar Jacobian blocks `(dP, dQ) / d(theta, |V|)` for a 2-port branch.
#[derive(Clone, Copy, Debug, Default)]
pub struct TwoPortLinearization {
    /// Complex power leaving internal bus `g` into the 2-port branch.
    pub s_g: Complex64,
    /// Complex power leaving host bus `s` into the 2-port branch.
    pub s_s: Complex64,
    /// Cross-coupling term `V_g * (y_gs * V_s)^*` (for 1-DOF PV shortcut `j_pp = -c_gs.im`).
    pub c_gs: Complex64,
    /// `d(P_g, Q_g) / d(theta_g, |V_g|)`.
    pub j_gg: [[f64; 2]; 2],
    /// `d(P_g, Q_g) / d(theta_s, |V_s|)`.
    pub j_gs: [[f64; 2]; 2],
    /// `d(P_s, Q_s) / d(theta_g, |V_g|)`.
    pub j_sg: [[f64; 2]; 2],
    /// Direct `d(P_s, Q_s) / d(theta_s, |V_s|)`.
    pub j_ss_dir: [[f64; 2]; 2],
}

impl TwoPortAdmittance {
    /// Evaluate exact complex flows and all four `2 x 2` polar Jacobian blocks in one pass.
    #[inline]
    pub fn linearize(
        &self,
        v_g: Complex64,
        vm_g: f64,
        inv_vg: f64,
        v_s: Complex64,
        vm_s: f64,
        inv_vs: f64,
    ) -> TwoPortLinearization {
        let c_gg = Complex64::new(vm_g * vm_g, 0.0) * self.y_gg.conj();
        let c_gs = v_g * (self.y_gs * v_s).conj();
        let s_g = c_gg + c_gs;

        let c_ss = Complex64::new(vm_s * vm_s, 0.0) * self.y_ss.conj();
        let c_sg = v_s * (self.y_sg * v_g).conj();
        let s_s = c_ss + c_sg;

        TwoPortLinearization {
            s_g,
            s_s,
            c_gs,
            j_gg: [
                [-c_gs.im, (s_g.re + c_gg.re) * inv_vg],
                [c_gs.re, (s_g.im + c_gg.im) * inv_vg],
            ],
            j_gs: [[c_gs.im, c_gs.re * inv_vs], [-c_gs.re, c_gs.im * inv_vs]],
            j_sg: [[c_sg.im, c_sg.re * inv_vg], [-c_sg.re, c_sg.im * inv_vg]],
            j_ss_dir: [
                [-c_sg.im, (s_s.re + c_ss.re) * inv_vs],
                [c_sg.re, (s_s.im + c_ss.im) * inv_vs],
            ],
        }
    }
}

/// Single conjugate-mirror element returning `(j11, j21)` for row `Q_s` against bus `j`.
/// Here `ek = v[s].re`, `fk = -v[s].im`, `yi = y[mirror[p]]`.
#[inline(always)]
pub fn row_q_pair(yi: Complex64, ek: f64, fk: f64, vj: Complex64) -> (f64, f64) {
    let fj = -vj.im;
    let va_re = yi.re * ek - yi.im * fk;
    let va_im = yi.re * fk + yi.im * ek;
    let j11 = fj * va_re - vj.re * va_im;
    let j21 = -(vj.re * va_re + fj * va_im);
    (j11, j21)
}

/// Semismooth Box-MCP classifier for a local PV generator (`Q in [q_min, q_max]`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn classify_local_box_mcp(
    q_gen: f64,
    v_mag: f64,
    v_set_pu: f64,
    q_min_pu: f64,
    q_max_pu: f64,
    gamma: f64,
    prev_mode: LocalPvMode,
    allow_release: bool,
) -> LocalPvMode {
    let mut br =
        crate::qlim::kernels::evaluate_box_mcp(q_gen, v_mag, v_set_pu, q_min_pu, q_max_pu, gamma)
            .branch;
    if q_max_pu > q_min_pu
        && matches!(
            (prev_mode, br),
            (LocalPvMode::QMin, crate::qlim::kernels::BoxBranch::Upper)
                | (LocalPvMode::QMax, crate::qlim::kernels::BoxBranch::Lower)
        )
    {
        br = crate::qlim::kernels::BoxBranch::Interior;
    }
    br.local(prev_mode, allow_release)
}

/// Semismooth Box-MCP classifier for a scalar remote/POI voltage controller (`lambda in [min, max]`).
/// Returns `(new_mode, complementarity_residual)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn classify_scalar_rvc(
    lam: f64,
    v_mag: f64,
    v_set_pu: f64,
    lambda_min: f64,
    lambda_max: f64,
    gamma: f64,
    prev_mode: RemoteMode,
    allow_release: bool,
) -> (RemoteMode, f64) {
    if lambda_min >= lambda_max {
        return (RemoteMode::AtMax, lam - lambda_max);
    }
    use crate::qlim::kernels::{BoxBranch, evaluate_box_mcp};
    let ev = evaluate_box_mcp(lam, v_mag, v_set_pu, lambda_min, lambda_max, gamma);
    let mut br = ev.branch;
    if matches!(
        (prev_mode, br),
        (RemoteMode::AtMin, BoxBranch::Upper) | (RemoteMode::AtMax, BoxBranch::Lower)
    ) {
        br = BoxBranch::Interior;
    }
    let mode = match br {
        BoxBranch::Lower => RemoteMode::AtMin,
        BoxBranch::Upper => RemoteMode::AtMax,
        BoxBranch::Interior if !allow_release => {
            return remote_branch(
                prev_mode, lam, v_mag, v_set_pu, lambda_min, lambda_max, gamma,
            );
        }
        BoxBranch::Interior => RemoteMode::Regulating,
    };
    let phi = if br == ev.branch {
        ev.phi
    } else {
        gamma * (v_mag - v_set_pu)
    };
    (mode, phi)
}

/// Residual on a prescribed smooth extension, even across a switching surface.
pub(crate) fn remote_branch(
    mode: RemoteMode,
    m: f64,
    x: f64,
    target: f64,
    lo: f64,
    hi: f64,
    gamma: f64,
) -> (RemoteMode, f64) {
    (
        mode,
        match mode {
            RemoteMode::Regulating => gamma * (x - target),
            RemoteMode::AtMin => m - lo,
            RemoteMode::AtMax => m - hi,
        },
    )
}

/// Guard a bus voltage magnitude step `vm + damp * dvm >= min_vm` (with optional max step magnitude).
#[inline]
pub fn tighten_vm_damping(
    mut damp: f64,
    vm: f64,
    dvm: f64,
    min_vm: f64,
    max_step: Option<f64>,
) -> f64 {
    if let Some(cap) = max_step {
        let abs_d = dvm.abs();
        if damp * abs_d > cap {
            damp = damp.min(cap / abs_d);
        }
    }
    if vm + damp * dvm < min_vm {
        let allowed = (min_vm - vm) / dvm;
        if allowed > 0.0 {
            damp = damp.min(0.5 * allowed);
        }
    }
    damp
}

/// Reusable column-major dense buffer (`n_rows x n_cols`) with zero raw offset arithmetic.
#[derive(Clone, Debug, Default)]
pub struct DenseCols {
    data: Vec<f64>,
    n_rows: usize,
    n_cols: usize,
}

impl DenseCols {
    pub fn resize_zero(&mut self, n_rows: usize, n_cols: usize) {
        self.n_rows = n_rows;
        self.n_cols = n_cols;
        let len = n_rows * n_cols;
        self.data.resize(len, 0.0);
        self.data[..len].fill(0.0);
    }

    #[inline]
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    #[inline]
    pub fn n_cols(&self) -> usize {
        self.n_cols
    }

    #[inline]
    pub fn col(&self, c: usize) -> &[f64] {
        let off = c * self.n_rows;
        &self.data[off..off + self.n_rows]
    }

    #[inline]
    pub fn col_mut(&mut self, c: usize) -> &mut [f64] {
        let off = c * self.n_rows;
        &mut self.data[off..off + self.n_rows]
    }

    #[inline]
    pub fn cols_from_mut(&mut self, start_col: usize) -> &mut [f64] {
        let off = start_col * self.n_rows;
        &mut self.data[off..self.n_rows * self.n_cols]
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data[..self.n_rows * self.n_cols]
    }
}

/// Invert a `2 x 2` matrix with pivot guard.
#[inline]
pub fn invert_2x2(m: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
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
pub fn mat2_vec(m: [[f64; 2]; 2], v: [f64; 2]) -> [f64; 2] {
    [
        m[0][0] * v[0] + m[0][1] * v[1],
        m[1][0] * v[0] + m[1][1] * v[1],
    ]
}

#[inline]
pub fn mat2_mul(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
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
