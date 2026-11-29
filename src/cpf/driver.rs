//! Unified predictor-corrector Continuation Power Flow driver.
//!
//! Operates strictly against [`CpfKernel`], so standard unconstrained CPF (`k = 0`)
//! and augmented QLim/RVC/Promotion CPF (`k >= 0`) execute the exact same continuation,
//! step-control, bifurcation-detection, and nose-refinement logic with zero duplication.

use std::time::Instant;

use crate::cpf::{CpfNose, CpfStats, CpfTermination};

use super::kernel::{
    BifurcationType, CpfKernel, CpfPointRecord, CpfRunOptions, CpfStudyReport,
};

/// Execute a full continuation trace on any installed [`CpfKernel`].
pub fn run_continuation_driver(
    kernel: &mut dyn CpfKernel,
    opts: &CpfRunOptions,
) -> Result<CpfStudyReport, String> {
    opts.validate()?;
    let started = Instant::now();
    let mut factorizations = 0usize;
    let mut resolves = 0usize;

    // 1. Solve base operating point at `lambda = opts.base_lambda`.
    let base_iters = kernel.solve_base_point(
        opts.base_lambda,
        opts.cpf.tol,
        opts.cpf.base_max_iter,
        &mut factorizations,
        &mut resolves,
    )?;
    kernel.commit_accepted_point();

    // 2. Compute initial tangent at the base point.
    let mut tangent_out = kernel.compute_tangent(
        None,
        opts.track_spectral,
        &mut factorizations,
        &mut resolves,
    )?;
    let t_lambda0 = tangent_out.tangent.lambda.abs().max(1e-12);

    let mut points = vec![kernel.extract_point(
        base_iters,
        tangent_out.tangent.lambda,
        tangent_out.sigma_min_j0,
        tangent_out.sigma_min_s,
    )];

    let mut sigma = opts.cpf.step0;
    let mut termination = CpfTermination::MaxPointsReached;
    let mut bifurcation = BifurcationType::None;
    let mut nose: Option<CpfNose> = None;
    let mut nose_point_idx: Option<usize> = None;
    let mut lower_points_remaining = opts.trace_lower_branch_points;

    // 3. Predictor-corrector continuation loop.
    loop {
        if points.len() >= opts.cpf.max_points {
            break;
        }
        kernel.save_checkpoint();

        let sigma_eff = sigma * (tangent_out.tangent.lambda.abs() / t_lambda0).clamp(0.08, 1.0);
        let pred = kernel.apply_prediction(&tangent_out.tangent, sigma_eff);

        match kernel.run_corrector(
            &pred,
            &tangent_out.tangent,
            opts.cpf.tol,
            opts.cpf.max_corr_iter,
            &mut factorizations,
            &mut resolves,
        ) {
            Ok(corr) => {
                let prev_tangent = tangent_out.tangent.clone();
                let next_out = match kernel.compute_tangent(
                    Some(&prev_tangent),
                    opts.track_spectral,
                    &mut factorizations,
                    &mut resolves,
                ) {
                    Ok(out) => out,
                    Err(_) => {
                        // Step landed too close to a singular point; shrink and retry.
                        kernel.rollback_checkpoint();
                        sigma *= opts.cpf.step_shrink;
                        if sigma < opts.cpf.step_min {
                            if nose.is_none() {
                                termination = CpfTermination::StepBelowMinimum;
                            }
                            break;
                        }
                        continue;
                    }
                };

                sigma = (sigma * opts.cpf.step_grow).min(opts.cpf.step_max);
                kernel.commit_accepted_point();

                let pt = kernel.extract_point(
                    corr.iterations,
                    next_out.tangent.lambda,
                    next_out.sigma_min_j0,
                    next_out.sigma_min_s,
                );
                let cur_loading = pt.lambda;
                points.push(pt);

                if nose.is_none() && next_out.tangent.lambda < 0.0 && prev_tangent.lambda >= 0.0 {
                    bifurcation = if corr.newly_clamped_orig_buses.is_empty() {
                        BifurcationType::SaddleNode
                    } else {
                        BifurcationType::LimitInduced {
                            trigger_buses: corr.newly_clamped_orig_buses,
                        }
                    };
                    nose_point_idx = Some(points.len() - 1);
                    nose = Some(compute_nose_estimate(&points, &bifurcation));
                    termination = CpfTermination::NosePassed;
                    if lower_points_remaining == 0 {
                        break;
                    }
                } else if nose.is_some() {
                    if lower_points_remaining == 0 || cur_loading <= 0.1 * opts.base_lambda {
                        break;
                    }
                    lower_points_remaining -= 1;
                }

                tangent_out = next_out;
            }
            Err(()) => {
                kernel.rollback_checkpoint();
                sigma *= opts.cpf.step_shrink;
                if sigma < opts.cpf.step_min {
                    // Test whether we have zoomed into a sharp Limit-Induced Bifurcation corner.
                    let probe_step = (opts.cpf.step_min * 8.0).max(1e-3);
                    if nose.is_none()
                        && tangent_out.tangent.lambda > 0.0
                        && let Some(lib) = kernel.try_turn_lib_corner(
                            &tangent_out.tangent,
                            probe_step,
                            opts.track_spectral,
                            &mut factorizations,
                            &mut resolves,
                        )
                    {
                        kernel.commit_accepted_point();
                        bifurcation = BifurcationType::LimitInduced {
                            trigger_buses: lib.trigger_buses,
                        };
                        points.push(kernel.extract_point(
                            0,
                            lib.post_tangent.tangent.lambda,
                            lib.post_tangent.sigma_min_j0,
                            lib.post_tangent.sigma_min_s,
                        ));
                        nose_point_idx = Some(points.len() - 1);
                        nose = Some(compute_nose_estimate(&points, &bifurcation));
                        termination = CpfTermination::NosePassed;
                        if lower_points_remaining == 0 {
                            break;
                        }
                        tangent_out = lib.post_tangent;
                        sigma = (opts.cpf.step0 * 0.5).max(opts.cpf.step_min * 8.0);
                        continue;
                    }
                    if nose.is_none() {
                        termination = CpfTermination::StepBelowMinimum;
                    }
                    break;
                }
            }
        }
    }

    if let Some(idx) = nose_point_idx {
        let end = (idx + 1).min(points.len());
        nose = Some(compute_nose_estimate(&points[..end], &bifurcation));
    }

    Ok(CpfStudyReport {
        points,
        nose,
        bifurcation,
        termination,
        stats: CpfStats {
            factorizations,
            resolves,
            elapsed: started.elapsed(),
        },
    })
}

/// Estimate the nose point from accepted curve points.
/// Uses 3-point chord-length quadratic interpolation for smooth SNBs, and direct
/// maximum-loading selection for sharp LIB corners (where the curve is non-smooth).
fn compute_nose_estimate(points: &[CpfPointRecord], bif: &BifurcationType) -> CpfNose {
    let max_pt = points
        .iter()
        .max_by(|a, b| a.lambda.partial_cmp(&b.lambda).unwrap())
        .unwrap();
    if matches!(bif, BifurcationType::LimitInduced { .. }) || points.len() < 3 {
        return CpfNose {
            lambda: max_pt.lambda,
            voltage: max_pt.voltage.clone(),
        };
    }
    let n = points.len();
    let (p0, p1, p2) = (&points[n - 3], &points[n - 2], &points[n - 1]);
    let dist = |a: &CpfPointRecord, b: &CpfPointRecord| -> f64 {
        let mut s = (b.lambda - a.lambda).powi(2);
        for i in 0..a.voltage.len() {
            s += (b.voltage[i].norm() - a.voltage[i].norm()).powi(2)
                + (b.voltage[i].arg() - a.voltage[i].arg()).powi(2);
        }
        s.sqrt()
    };
    let s1 = dist(p0, p1);
    let s2 = s1 + dist(p1, p2);
    if s1 < 1e-12 || s2 - s1 < 1e-12 {
        return CpfNose {
            lambda: max_pt.lambda,
            voltage: max_pt.voltage.clone(),
        };
    }
    let (l0, l1, l2) = (p0.lambda, p1.lambda, p2.lambda);
    let a = ((l2 - l0) / s2 - (l1 - l0) / s1) / (s2 - s1);
    let b = (l1 - l0) / s1 - a * s1;
    if a >= 0.0 {
        return CpfNose {
            lambda: max_pt.lambda,
            voltage: max_pt.voltage.clone(),
        };
    }
    let s_star = -b / (2.0 * a);
    if !(0.0..=s2).contains(&s_star) {
        return CpfNose {
            lambda: max_pt.lambda,
            voltage: max_pt.voltage.clone(),
        };
    }
    let lambda_nose = a * s_star * s_star + b * s_star + l0;
    let mut v_nose = p0.voltage.clone();
    for i in 0..v_nose.len() {
        let (v0, v1, v2) = (p0.voltage[i], p1.voltage[i], p2.voltage[i]);
        let av = ((v2 - v0) / s2 - (v1 - v0) / s1) / (s2 - s1);
        let bv = (v1 - v0) / s1 - av * s1;
        v_nose[i] = av * s_star * s_star + bv * s_star + v0;
    }
    CpfNose {
        lambda: lambda_nose,
        voltage: v_nose,
    }
}
