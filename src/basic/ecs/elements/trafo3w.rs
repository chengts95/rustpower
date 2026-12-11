//! First-class 3-winding transformer element (`Trafo3W` + `Port3Bus`) with exact internal
//! star-point linear Schur elimination and EMT-style local result recovery.
//!
//! Zero fake `Star_*` buses are injected into the host grid:
//! - `admittance_matrix_pu()` algebraically eliminates the internal star point `V_star` into an
//!   exact 3x3 port admittance matrix in system per-unit, handling both negative winding reactance
//!   (`x_k < 0`) and exact zero-impedance legs (`z_k == 0`) without dropping windings.
//! - `recover_v_star()` and `compute_result()` recover the exact internal star voltage and all
//!   three winding powers, losses, and loading percentages locally after convergence.

use bevy_archive::prelude::SnapshotRegistry;
use bevy_ecs::prelude::*;
use nalgebra::{Matrix3, Vector3};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use super::bus::SnaptShotRegGroup;

/// Three external bus labels (`BusID`) for a 3-port element such as [`Trafo3W`].
#[derive(Component, Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Port3Bus {
    pub bus1: i64,
    pub bus2: i64,
    pub bus3: i64,
}

impl Port3Bus {
    #[inline]
    pub const fn new(bus1: i64, bus2: i64, bus3: i64) -> Self {
        Self { bus1, bus2, bus3 }
    }
}

/// First-class 3-winding transformer in system per-unit star-equivalent parameters.
#[derive(Component, Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Trafo3W {
    /// Star-leg 1 series resistance in system per-unit.
    pub r1_pu: f64,
    /// Star-leg 1 series reactance in system per-unit (may be negative).
    pub x1_pu: f64,
    /// Star-leg 2 series resistance in system per-unit.
    pub r2_pu: f64,
    /// Star-leg 2 series reactance in system per-unit (may be negative).
    pub x2_pu: f64,
    /// Star-leg 3 series resistance in system per-unit.
    pub r3_pu: f64,
    /// Star-leg 3 series reactance in system per-unit (may be negative).
    pub x3_pu: f64,
    /// Port-1 off-nominal tap ratio (`1.0` = nominal).
    pub tap1: f64,
    /// Port-1 phase shift in degrees.
    pub shift1_deg: f64,
    /// Port-2 off-nominal tap ratio (`1.0` = nominal).
    pub tap2: f64,
    /// Port-2 phase shift in degrees.
    pub shift2_deg: f64,
    /// Port-3 off-nominal tap ratio (`1.0` = nominal).
    pub tap3: f64,
    /// Port-3 phase shift in degrees.
    pub shift3_deg: f64,
    /// External magnetizing conductance on winding-1 port in system per-unit (PSS/E `CM=1`).
    pub g_mag1_pu: f64,
    /// External magnetizing susceptance on winding-1 port in system per-unit (PSS/E `CM=1`).
    pub b_mag1_pu: f64,
    /// Optional shunt conductance at the internal star point in system per-unit.
    #[serde(default)]
    pub g_star_pu: f64,
    /// Optional shunt susceptance at the internal star point in system per-unit.
    #[serde(default)]
    pub b_star_pu: f64,
    /// Winding 1 in-service status.
    pub wdg1_in_service: bool,
    /// Winding 2 in-service status.
    pub wdg2_in_service: bool,
    /// Winding 3 in-service status.
    pub wdg3_in_service: bool,
    /// Optional winding-1 thermal rating (MVA, `0.0` = unrated).
    #[serde(default)]
    pub rate1_mva: f64,
    /// Optional winding-2 thermal rating (MVA, `0.0` = unrated).
    #[serde(default)]
    pub rate2_mva: f64,
    /// Optional winding-3 thermal rating (MVA, `0.0` = unrated).
    #[serde(default)]
    pub rate3_mva: f64,
}

impl Default for Trafo3W {
    fn default() -> Self {
        Self {
            r1_pu: 0.0,
            x1_pu: 0.05,
            r2_pu: 0.0,
            x2_pu: 0.05,
            r3_pu: 0.0,
            x3_pu: 0.05,
            tap1: 1.0,
            shift1_deg: 0.0,
            tap2: 1.0,
            shift2_deg: 0.0,
            tap3: 1.0,
            shift3_deg: 0.0,
            g_mag1_pu: 0.0,
            b_mag1_pu: 0.0,
            g_star_pu: 0.0,
            b_star_pu: 0.0,
            wdg1_in_service: true,
            wdg2_in_service: true,
            wdg3_in_service: true,
            rate1_mva: 0.0,
            rate2_mva: 0.0,
            rate3_mva: 0.0,
        }
    }
}

/// Local EMT-style converged post-processing result for a [`Trafo3W`] entity.
#[derive(Component, Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Trafo3WResult {
    pub id: u64,
    pub bus1: i64,
    pub bus2: i64,
    pub bus3: i64,
    /// Exact algebraically recovered internal star-point voltage (p.u.).
    pub v_star_pu: Complex64,
    pub p1_mw: f64,
    pub q1_mvar: f64,
    pub p2_mw: f64,
    pub q2_mvar: f64,
    pub p3_mw: f64,
    pub q3_mvar: f64,
    pub pl_mw: f64,
    pub ql_mvar: f64,
    pub loading1_pct: f64,
    pub loading2_pct: f64,
    pub loading3_pct: f64,
}

impl Trafo3W {
    /// Construct from pairwise short-circuit impedances `(z12, z23, z31)` in system per-unit:
    /// `z1 = (z12 + z31 - z23) / 2`, `z2 = (z12 + z23 - z31) / 2`, `z3 = (z23 + z31 - z12) / 2`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_pairwise_pu(
        z12: Complex64,
        z23: Complex64,
        z31: Complex64,
        tap1: f64,
        shift1_deg: f64,
        tap2: f64,
        shift2_deg: f64,
        tap3: f64,
        shift3_deg: f64,
        y_mag1: Complex64,
        y_star: Complex64,
        wdg_in_service: [bool; 3],
        rates_mva: [f64; 3],
    ) -> Self {
        let z1 = (z12 + z31 - z23) * 0.5;
        let z2 = (z12 + z23 - z31) * 0.5;
        let z3 = (z23 + z31 - z12) * 0.5;
        Self {
            r1_pu: z1.re,
            x1_pu: z1.im,
            r2_pu: z2.re,
            x2_pu: z2.im,
            r3_pu: z3.re,
            x3_pu: z3.im,
            tap1: sanitize_tap(tap1),
            shift1_deg,
            tap2: sanitize_tap(tap2),
            shift2_deg,
            tap3: sanitize_tap(tap3),
            shift3_deg,
            g_mag1_pu: y_mag1.re,
            b_mag1_pu: y_mag1.im,
            g_star_pu: y_star.re,
            b_star_pu: y_star.im,
            wdg1_in_service: wdg_in_service[0],
            wdg2_in_service: wdg_in_service[1],
            wdg3_in_service: wdg_in_service[2],
            rate1_mva: rates_mva[0],
            rate2_mva: rates_mva[1],
            rate3_mva: rates_mva[2],
        }
    }

    #[inline]
    fn legs(&self) -> [(Complex64, Complex64, Complex64, bool); 3] {
        let a1 = Complex64::from_polar(sanitize_tap(self.tap1), self.shift1_deg.to_radians());
        let a2 = Complex64::from_polar(sanitize_tap(self.tap2), self.shift2_deg.to_radians());
        let a3 = Complex64::from_polar(sanitize_tap(self.tap3), self.shift3_deg.to_radians());
        [
            (
                Complex64::new(self.r1_pu, self.x1_pu),
                a1,
                Complex64::new(self.g_mag1_pu, self.b_mag1_pu),
                self.wdg1_in_service,
            ),
            (
                Complex64::new(self.r2_pu, self.x2_pu),
                a2,
                Complex64::new(0.0, 0.0),
                self.wdg2_in_service,
            ),
            (
                Complex64::new(self.r3_pu, self.x3_pu),
                a3,
                Complex64::new(0.0, 0.0),
                self.wdg3_in_service,
            ),
        ]
    }

    /// Exact 3x3 external port admittance matrix in system per-unit obtained by linear Schur
    /// elimination of the internal star point `V_star`.
    ///
    /// Handles both normal non-zero legs (including negative reactance `x_k < 0`) and exact
    /// zero-impedance leg limit (`|z_w| == 0`, pinning `V_star = V_w / a_w`).
    pub fn admittance_matrix_pu(&self) -> Matrix3<Complex64> {
        const Z_EPS_SQ: f64 = 1e-24;
        let legs = self.legs();
        let y_star = Complex64::new(self.g_star_pu, self.b_star_pu);

        let mut zero_legs = [false; 3];
        let mut zero_count = 0usize;
        let mut active_count = 0usize;
        for (i, &(z, _, _, active)) in legs.iter().enumerate() {
            if active {
                active_count += 1;
                if z.norm_sqr() <= Z_EPS_SQ {
                    zero_legs[i] = true;
                    zero_count += 1;
                }
            }
        }
        if active_count == 0 {
            return Matrix3::zeros();
        }

        // Exact limit when a single in-service leg `w` has zero impedance: `V_star = V_w / a_w`.
        if zero_count == 1 {
            let w = zero_legs.iter().position(|&z| z).unwrap();
            let aw = legs[w].1;
            let aw_sq = aw.norm_sqr();
            let mut y = Matrix3::zeros();
            let mut y_rem = y_star;
            for k in 0..3 {
                let (zk, ak, y_mag_k, active) = legs[k];
                if !active {
                    continue;
                }
                if k == w {
                    y[(w, w)] += y_mag_k;
                    continue;
                }
                let yk = Complex64::new(1.0, 0.0) / zk;
                y_rem += yk;
                y[(k, k)] += yk / ak.norm_sqr() + y_mag_k;
                y[(k, w)] += -yk / (ak.conj() * aw);
                y[(w, k)] += -yk / (ak * aw.conj());
            }
            y[(w, w)] += y_rem / aw_sq;
            return y;
        }

        // General linear Schur elimination (regularize only if 2+ legs are identically zero).
        let mut yk = [Complex64::new(0.0, 0.0); 3];
        let mut c = [Complex64::new(0.0, 0.0); 3];
        let mut r = [Complex64::new(0.0, 0.0); 3];
        let mut d = [Complex64::new(0.0, 0.0); 3];
        let mut y_mm = y_star;

        for k in 0..3 {
            let (mut zk, ak, y_mag_k, active) = legs[k];
            if !active {
                continue;
            }
            if zk.norm_sqr() <= Z_EPS_SQ {
                zk = Complex64::new(0.0, 1e-12);
            }
            let y_leg = Complex64::new(1.0, 0.0) / zk;
            yk[k] = y_leg;
            y_mm += y_leg;
            c[k] = -y_leg / ak.conj();
            r[k] = -y_leg / ak;
            d[k] = y_leg / ak.norm_sqr() + y_mag_k;
        }

        let mut y = Matrix3::zeros();
        let inv_ymm = if y_mm.norm_sqr() > Z_EPS_SQ {
            Complex64::new(1.0, 0.0) / y_mm
        } else {
            Complex64::new(0.0, 0.0)
        };
        for p in 0..3 {
            for q in 0..3 {
                let diag = if p == q {
                    d[p]
                } else {
                    Complex64::new(0.0, 0.0)
                };
                y[(p, q)] = diag - c[p] * r[q] * inv_ymm;
            }
        }
        y
    }

    /// Exact closed-form recovery of the eliminated internal star-point voltage `V_star` (p.u.).
    pub fn recover_v_star(&self, v1: Complex64, v2: Complex64, v3: Complex64) -> Complex64 {
        const Z_EPS_SQ: f64 = 1e-24;
        let legs = self.legs();
        let vs = [v1, v2, v3];
        let y_star = Complex64::new(self.g_star_pu, self.b_star_pu);

        let mut zero_leg = None;
        let mut zero_count = 0usize;
        for (i, &(z, _, _, active)) in legs.iter().enumerate() {
            if active && z.norm_sqr() <= Z_EPS_SQ {
                zero_leg = Some(i);
                zero_count += 1;
            }
        }
        if zero_count == 1 {
            let w = zero_leg.unwrap();
            return vs[w] / legs[w].1;
        }

        let mut num = Complex64::new(0.0, 0.0);
        let mut den = y_star;
        for k in 0..3 {
            let (mut zk, ak, _, active) = legs[k];
            if !active {
                continue;
            }
            if zk.norm_sqr() <= Z_EPS_SQ {
                zk = Complex64::new(0.0, 1e-12);
            }
            let yk = Complex64::new(1.0, 0.0) / zk;
            num += (yk / ak) * vs[k];
            den += yk;
        }
        if den.norm_sqr() > Z_EPS_SQ {
            num / den
        } else {
            Complex64::new(0.0, 0.0)
        }
    }

    /// Compute exact local EMT-style engineering outputs (star voltage, 3-winding P/Q, losses, loading %).
    pub fn compute_result(
        &self,
        id: u64,
        ports: Port3Bus,
        v1: Complex64,
        v2: Complex64,
        v3: Complex64,
        sbase: f64,
    ) -> Trafo3WResult {
        let y = self.admittance_matrix_pu();
        let v = Vector3::new(v1, v2, v3);
        let i = y * v;
        let s1 = v1 * i[0].conj() * sbase;
        let s2 = v2 * i[1].conj() * sbase;
        let s3 = v3 * i[2].conj() * sbase;
        let loading = |s: Complex64, rate: f64| {
            if rate > 0.0 {
                s.norm() / rate * 100.0
            } else {
                0.0
            }
        };
        Trafo3WResult {
            id,
            bus1: ports.bus1,
            bus2: ports.bus2,
            bus3: ports.bus3,
            v_star_pu: self.recover_v_star(v1, v2, v3),
            p1_mw: s1.re,
            q1_mvar: s1.im,
            p2_mw: s2.re,
            q2_mvar: s2.im,
            p3_mw: s3.re,
            q3_mvar: s3.im,
            pl_mw: s1.re + s2.re + s3.re,
            ql_mvar: s1.im + s2.im + s3.im,
            loading1_pct: loading(s1, self.rate1_mva),
            loading2_pct: loading(s2, self.rate2_mva),
            loading3_pct: loading(s3, self.rate3_mva),
        }
    }
}

#[inline]
fn sanitize_tap(t: f64) -> f64 {
    if t.abs() < 1e-12 { 1.0 } else { t }
}

/// Snapshot registration group for [`Port3Bus`] and [`Trafo3W`].
pub struct Trafo3WSnapshotReg;

impl SnaptShotRegGroup for Trafo3WSnapshotReg {
    fn register_snap_shot(reg: &mut SnapshotRegistry) {
        reg.register::<Port3Bus>();
        reg.register::<Trafo3W>();
    }
}
