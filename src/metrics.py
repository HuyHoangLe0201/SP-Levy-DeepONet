"""Evaluation metrics for probability preservation, global accuracy, and heavy-tail fidelity."""

from __future__ import annotations

import numpy as np


def compute_all_metrics(
    x_grid: np.ndarray,
    p_pred: np.ndarray,
    p_true: np.ndarray,
    kappa_true: float | None = None,
    tail_range: tuple[float, float] = (1.0e-6, 1.0e-2),
    whole_space_mass: float | None = None,
) -> dict[str, float]:
    """Compute structural, global distributional, and heavy-tail metrics on 1D grid."""
    x = np.asarray(x_grid, dtype=np.float64)
    pp = np.asarray(p_pred, dtype=np.float64)
    pt = np.asarray(p_true, dtype=np.float64)

    negativity_rate = float(np.mean(pp < 0.0))
    mass_grid = float(np.trapezoid(pp, x))
    mass_violation = abs((whole_space_mass if whole_space_mass is not None else mass_grid) - 1.0)

    pp_pos = np.maximum(pp, 1e-30)
    pt_pos = np.maximum(pt, 1e-30)

    # Bregman KL(p_true || p_pred) = int (pt*log(pt/pp) + pp - pt) dx >= 0
    integrand_kl = np.where(pt > 1e-15, pt_pos * (np.log(pt_pos) - np.log(pp_pos)) + (pp_pos - pt_pos), np.maximum(pp, 0.0))
    kl_div = float(max(0.0, np.trapezoid(integrand_kl, x)))
    tv_dist = 0.5 * float(np.trapezoid(np.abs(pp - pt), x))

    # Wasserstein-1 = int |CDF_pred - CDF_true| dx
    dx = np.diff(x)
    cdf_p = np.concatenate([[0.0], np.cumsum(0.5 * (np.maximum(pp[:-1], 0.0) + np.maximum(pp[1:], 0.0)) * dx)])
    cdf_t = np.concatenate([[0.0], np.cumsum(0.5 * (pt[:-1] + pt[1:]) * dx)])
    w1_dist = float(np.trapezoid(np.abs(cdf_p - cdf_t), x))

    # Global L2 relative error
    denom_l2 = math_sqrt_trapz(pt ** 2, x)
    global_rel_l2 = math_sqrt_trapz((pp - pt) ** 2, x) / max(denom_l2, 1e-12)

    # Tail RMS Relative Error: sqrt(mean_{Omega_tail} ((p_pred - p_true)/p_true)^2),
    # weighting every density decade in [tail_min, tail_max] equally across uniform grid nodes.
    t_lo, t_hi = tail_range
    tail_mask = (pt >= t_lo) & (pt <= t_hi)
    if np.sum(tail_mask) >= 4:
        rel_err = np.abs(pp[tail_mask] - pt[tail_mask]) / pt[tail_mask]
        tail_rel_l2 = float(np.sqrt(np.mean(rel_err ** 2)))
    else:
        tail_rel_l2 = float("nan")

    # Estimated tail exponent via OLS log-log fit on outer tail region
    tail_exp_err = float("nan")
    if kappa_true is not None:
        outer_mask = (np.abs(x) >= 4.0) & (pt >= 1e-7) & (pp > 1e-12)
        if np.sum(outer_mask) >= 10:
            lx = np.log(np.abs(x[outer_mask]))
            lp = np.log(pp[outer_mask])
            slope, _ = np.polyfit(lx, lp, 1)
            kappa_hat = -slope - 1.0
            tail_exp_err = abs(float(kappa_hat) - float(kappa_true))

    return {
        "mass_violation": float(mass_violation),
        "negativity_rate": negativity_rate,
        "kl_div": kl_div,
        "tv_dist": tv_dist,
        "wasserstein_1": w1_dist,
        "global_rel_l2": float(global_rel_l2),
        "tail_rel_l2": tail_rel_l2,
        "tail_exp_err": tail_exp_err,
    }


def math_sqrt_trapz(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.sqrt(max(np.trapezoid(y, x), 0.0)))
