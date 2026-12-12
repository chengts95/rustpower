//! First-class generalized per-unit tap / phase-shifting / asymmetric `pi`-branch element.
//!
//! Unifies:
//! - Standard per-unit AC branches (including negative series reactance `x_pu < 0`)
//! - Off-nominal dual-side tap & phase-shifting transformers (PSS/E 2W, IEEE, BPA)
//! - Pandapower `impedance` elements (`rft_pu != rtf_pu`, `gf/bf/gt/bt`, `sn_mva != sbase`)
//!
//! All electrical parameters are stored directly in **system per-unit** so `create_y_bus`
//! stamps them directly into `Y_bus` without any `z_base` roundtrip or ghost `Port4MatPatch`.

use bevy_archive::prelude::SnapshotRegistry;
use bevy_ecs::prelude::*;
use nalgebra::Matrix2;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use super::bus::SnaptShotRegGroup;
use crate::basic::ecs::post_processing::LineResultData;

/// First-class generalized 2-port `pi`-branch in system per-unit.
///
/// Admittance matrix convention with complex turns ratios
/// `a1 = tap_from * exp(j * shift_from_deg)` on port 1 (`FromBus`) and
/// `a2 = tap_to` on port 2 (`ToBus`):
///
/// - `Y_11 = y_ft / |a1|^2 + (g_from_pu + j b_from_pu)`
/// - `Y_12 = -y_ft / (a1^* * a2)`
/// - `Y_21 = -y_tf / (a1 * a2^*)`
/// - `Y_22 = y_tf / |a2|^2 + (g_to_pu + j b_to_pu)`
///
/// where `y_ft = 1 / (r_pu + j x_pu)` and `y_tf = 1 / (r_tf_pu + j x_tf_pu)`.
#[derive(Component, Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PiBranch {
    /// Forward series resistance (`from -> to`) in system per-unit.
    pub r_pu: f64,
    /// Forward series reactance (`from -> to`) in system per-unit (negative values supported).
    pub x_pu: f64,
    /// Reverse series resistance (`to -> from`) in system per-unit (`== r_pu` for symmetric branches).
    pub r_tf_pu: f64,
    /// Reverse series reactance (`to -> from`) in system per-unit (`== x_pu` for symmetric branches).
    pub x_tf_pu: f64,
    /// Port-1 (`from`) external shunt conductance in system per-unit.
    pub g_from_pu: f64,
    /// Port-1 (`from`) external shunt susceptance in system per-unit.
    pub b_from_pu: f64,
    /// Port-2 (`to`) external shunt conductance in system per-unit.
    pub g_to_pu: f64,
    /// Port-2 (`to`) external shunt susceptance in system per-unit.
    pub b_to_pu: f64,
    /// Off-nominal tap ratio on port 1 (`from` side, `1.0` = nominal).
    pub tap_from: f64,
    /// Phase shift angle on port 1 (`from` side) in degrees (`0.0` = zero shift).
    pub shift_from_deg: f64,
    /// Off-nominal tap ratio on port 2 (`to` side, `1.0` = nominal).
    pub tap_to: f64,
    /// Optional apparent power thermal rating in MVA (`0.0` = unrated).
    #[serde(default)]
    pub rate_a_mva: f64,
}

impl Default for PiBranch {
    fn default() -> Self {
        Self {
            r_pu: 0.0,
            x_pu: 0.01,
            r_tf_pu: 0.0,
            x_tf_pu: 0.01,
            g_from_pu: 0.0,
            b_from_pu: 0.0,
            g_to_pu: 0.0,
            b_to_pu: 0.0,
            tap_from: 1.0,
            shift_from_deg: 0.0,
            tap_to: 1.0,
            rate_a_mva: 0.0,
        }
    }
}

impl PiBranch {
    /// Construct a symmetric generalized tap / phase-shifting `pi`-branch with external port shunts.
    #[allow(clippy::too_many_arguments)]
    pub fn symmetric(
        r_pu: f64,
        x_pu: f64,
        g_from_pu: f64,
        b_from_pu: f64,
        g_to_pu: f64,
        b_to_pu: f64,
        tap_from: f64,
        shift_from_deg: f64,
        tap_to: f64,
        rate_a_mva: f64,
    ) -> Self {
        Self {
            r_pu,
            x_pu,
            r_tf_pu: r_pu,
            x_tf_pu: x_pu,
            g_from_pu,
            b_from_pu,
            g_to_pu,
            b_to_pu,
            tap_from: sanitize_tap(tap_from),
            shift_from_deg,
            tap_to: sanitize_tap(tap_to),
            rate_a_mva,
        }
    }

    /// Construct a symmetric `pi`-branch whose shunts `(g_sh_from + j b_sh_from, g_sh_to + j b_sh_to)`
    /// reside **inside** the ideal tap ratios (`Y_11 = (y_s + y_sh1) / |a1|^2`,
    /// `Y_22 = (y_s + y_sh2) / |a2|^2`), such as standard IEEE / BPA branch conventions.
    #[allow(clippy::too_many_arguments)]
    pub fn from_internal_pi(
        r_pu: f64,
        x_pu: f64,
        g_sh_from: f64,
        b_sh_from: f64,
        g_sh_to: f64,
        b_sh_to: f64,
        tap_from: f64,
        shift_from_deg: f64,
        tap_to: f64,
        rate_a_mva: f64,
    ) -> Self {
        let t1 = sanitize_tap(tap_from);
        let t2 = sanitize_tap(tap_to);
        let inv_t1_sq = 1.0 / (t1 * t1);
        let inv_t2_sq = 1.0 / (t2 * t2);
        Self::symmetric(
            r_pu,
            x_pu,
            g_sh_from * inv_t1_sq,
            b_sh_from * inv_t1_sq,
            g_sh_to * inv_t2_sq,
            b_sh_to * inv_t2_sq,
            t1,
            shift_from_deg,
            t2,
            rate_a_mva,
        )
    }

    /// Construct directly from a Pandapower `impedance` table row, scaling from `sn_mva` onto `sbase`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_pandapower_impedance(
        rft_pu: f64,
        xft_pu: f64,
        rtf_pu: f64,
        xtf_pu: f64,
        gf_pu: f64,
        bf_pu: f64,
        gt_pu: f64,
        bt_pu: f64,
        sn_mva: f64,
        sbase: f64,
    ) -> Self {
        let sn = if sn_mva > 0.0 { sn_mva } else { sbase };
        let z_scale = sbase / sn;
        let y_scale = sn / sbase;
        Self {
            r_pu: rft_pu * z_scale,
            x_pu: xft_pu * z_scale,
            r_tf_pu: rtf_pu * z_scale,
            x_tf_pu: xtf_pu * z_scale,
            g_from_pu: gf_pu * y_scale,
            b_from_pu: bf_pu * y_scale,
            g_to_pu: gt_pu * y_scale,
            b_to_pu: bt_pu * y_scale,
            tap_from: 1.0,
            shift_from_deg: 0.0,
            tap_to: 1.0,
            rate_a_mva: sn_mva.max(0.0),
        }
    }

    /// Construct from a PSS/E AC branch record (already in system per-unit).
    #[allow(clippy::too_many_arguments)]
    pub fn from_psse_branch(
        r_pu: f64,
        x_pu: f64,
        b_pu: f64,
        gi_pu: f64,
        bi_pu: f64,
        gj_pu: f64,
        bj_pu: f64,
        rate_a_mva: f64,
    ) -> Self {
        Self::symmetric(
            r_pu,
            x_pu,
            gi_pu,
            0.5 * b_pu + bi_pu,
            gj_pu,
            0.5 * b_pu + bj_pu,
            1.0,
            0.0,
            1.0,
            rate_a_mva,
        )
    }

    /// Construct from a PSS/E 2-winding transformer (impedances & magnetizing admittance in system p.u.).
    #[allow(clippy::too_many_arguments)]
    pub fn from_psse_trafo2w(
        r_sys_pu: f64,
        x_sys_pu: f64,
        tap1: f64,
        shift1_deg: f64,
        tap2: f64,
        g_mag_pu: f64,
        b_mag_pu: f64,
        rate_a_mva: f64,
    ) -> Self {
        Self::symmetric(
            r_sys_pu, x_sys_pu, g_mag_pu, b_mag_pu, 0.0, 0.0, tap1, shift1_deg, tap2, rate_a_mva,
        )
    }

    /// Construct an exact generalized [`PiBranch`] directly from any 2x2 per-unit admittance matrix
    /// `Y = [[y11, y12], [y21, y22]]` (preserving off-nominal taps, phase shifts, and asymmetries
    /// to machine precision `< 1e-16` with `tap_from = tap_to = 1.0`).
    pub fn from_admittance_matrix_pu(y: Matrix2<Complex64>, rate_a_mva: f64) -> Self {
        let y_ft = -y[(0, 1)];
        let y_tf = -y[(1, 0)];
        let z_ft = if y_ft.norm_sqr() > 1e-24 {
            Complex64::new(1.0, 0.0) / y_ft
        } else {
            Complex64::new(0.0, 0.0)
        };
        let z_tf = if y_tf.norm_sqr() > 1e-24 {
            Complex64::new(1.0, 0.0) / y_tf
        } else {
            Complex64::new(0.0, 0.0)
        };
        let y_sh_from = y[(0, 0)] - y_ft;
        let y_sh_to = y[(1, 1)] - y_tf;
        Self {
            r_pu: z_ft.re,
            x_pu: z_ft.im,
            r_tf_pu: z_tf.re,
            x_tf_pu: z_tf.im,
            g_from_pu: y_sh_from.re,
            b_from_pu: y_sh_from.im,
            g_to_pu: y_sh_to.re,
            b_to_pu: y_sh_to.im,
            tap_from: 1.0,
            shift_from_deg: 0.0,
            tap_to: 1.0,
            rate_a_mva,
        }
    }

    /// Exact 2x2 branch admittance matrix in system per-unit.
    #[inline]
    pub fn admittance_matrix_pu(&self) -> Matrix2<Complex64> {
        let z_ft = Complex64::new(self.r_pu, self.x_pu);
        let z_tf = Complex64::new(self.r_tf_pu, self.x_tf_pu);
        let y_ft = if z_ft.norm_sqr() > 1e-24 {
            Complex64::new(1.0, 0.0) / z_ft
        } else {
            Complex64::new(0.0, 0.0)
        };
        let y_tf = if z_tf.norm_sqr() > 1e-24 {
            Complex64::new(1.0, 0.0) / z_tf
        } else {
            Complex64::new(0.0, 0.0)
        };
        let t1 = sanitize_tap(self.tap_from);
        let t2 = sanitize_tap(self.tap_to);
        let a1 = Complex64::from_polar(t1, self.shift_from_deg.to_radians());
        let a2 = Complex64::new(t2, 0.0);
        let y_sh_from = Complex64::new(self.g_from_pu, self.b_from_pu);
        let y_sh_to = Complex64::new(self.g_to_pu, self.b_to_pu);

        let y11 = y_ft / a1.norm_sqr() + y_sh_from;
        let y12 = -y_ft / (a1.conj() * a2);
        let y21 = -y_tf / (a1 * a2.conj());
        let y22 = y_tf / a2.norm_sqr() + y_sh_to;
        Matrix2::new(y11, y12, y21, y22)
    }

    /// Compute exact branch flows, losses, currents, and loading from converged port voltages.
    pub fn compute_line_result(
        &self,
        v_from: Complex64,
        v_to: Complex64,
        vn_from_kv: f64,
        vn_to_kv: f64,
        sbase: f64,
    ) -> LineResultData {
        const SQRT3: f64 = 1.7320508075688772;
        let y = self.admittance_matrix_pu();
        let i_from_pu = y[(0, 0)] * v_from + y[(0, 1)] * v_to;
        let i_to_pu = y[(1, 0)] * v_from + y[(1, 1)] * v_to;
        let s_from = v_from * i_from_pu.conj() * sbase;
        let s_to = v_to * i_to_pu.conj() * sbase;

        let i_from_ka = if vn_from_kv > 0.0 {
            i_from_pu.norm() * sbase / (SQRT3 * vn_from_kv)
        } else {
            0.0
        };
        let i_to_ka = if vn_to_kv > 0.0 {
            i_to_pu.norm() * sbase / (SQRT3 * vn_to_kv)
        } else {
            0.0
        };
        let s_max = s_from.norm().max(s_to.norm());
        let loading_percent = if self.rate_a_mva > 0.0 {
            s_max / self.rate_a_mva * 100.0
        } else {
            0.0
        };

        LineResultData {
            p_from_mw: s_from.re,
            q_from_mvar: s_from.im,
            p_to_mw: s_to.re,
            q_to_mvar: s_to.im,
            pl_mw: s_from.re + s_to.re,
            ql_mvar: s_from.im + s_to.im,
            i_from_ka,
            i_to_ka,
            i_ka: i_from_ka.max(i_to_ka),
            vm_from_pu: v_from.norm(),
            va_from_degree: v_from.arg().to_degrees(),
            vm_to_pu: v_to.norm(),
            va_to_degree: v_to.arg().to_degrees(),
            loading_percent,
        }
    }
}

#[inline]
fn sanitize_tap(t: f64) -> f64 {
    if t.abs() < 1e-12 { 1.0 } else { t }
}

/// Snapshot registration group for [`PiBranch`].
pub struct PiBranchSnapshotReg;

impl SnaptShotRegGroup for PiBranchSnapshotReg {
    fn register_snap_shot(reg: &mut SnapshotRegistry) {
        reg.register::<PiBranch>();
    }
}
