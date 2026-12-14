"""Empirical sample-budget O(N_min^-1) scaling check for Theorem 1 Dual-Defensive MIS."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.verify_theorem1 import (  # noqa: E402
    _deterministic_g_and_naive_cv2,
    _make_tail_density,
)
from src.levy_quadrature import (  # noqa: E402
    compute_outer_jump_rate,
    estimate_nonlocal_dual_defensive_mis,
)
from src.utils import set_seed  # noqa: E402


def run_scaling_audit() -> dict:
    set_seed(42)
    alpha = 1.5
    lam = 0.3
    eps = 0.05
    omega = 0.5
    n_trials = 2500
    n_blocks = 5
    block_size = n_trials // n_blocks
    n_mins = [8, 16, 32, 64, 128]
    x_probes = np.array([2.0, 6.0, 12.0], dtype=np.float64)

    regimes = [
        ("1D_Linear_OU", 1.5),
        ("1D_Quartic_Duffing", 3.5),
    ]

    lambda_eps = float(
        compute_outer_jump_rate(
            torch.tensor(alpha, dtype=torch.float64),
            torch.tensor(lam, dtype=torch.float64),
            eps,
        ).item()
    )

    m_pts = len(x_probes)
    x_t = torch.tensor(x_probes, dtype=torch.float64).view(1, 1, m_pts, 1).expand(n_trials, 1, m_pts, 1)
    alpha_t = torch.full((n_trials, 1, 1, 1), alpha, dtype=torch.float64)
    lam_t = torch.full((n_trials, 1, 1, 1), lam, dtype=torch.float64)

    output: dict = {
        "config": {
            "seed": 42,
            "alpha": alpha,
            "lam": lam,
            "eps": eps,
            "omega": omega,
            "n_trials": n_trials,
            "n_blocks": n_blocks,
            "n_mins": n_mins,
            "x_probes": x_probes.tolist(),
        },
        "regimes": {},
    }

    log_n = np.log(np.asarray(n_mins, dtype=np.float64))

    for regime_name, nu_tail in regimes:
        log_pdf_fn = _make_tail_density(nu_tail, ell=1.0)
        g_true, _ = _deterministic_g_and_naive_cv2(x_probes, log_pdf_fn, alpha, lam, eps, n_budget=128)
        log_px = log_pdf_fn(x_t)

        by_n: dict[str, dict[str, dict[str, float]]] = {}
        cv2_matrix = np.zeros((len(n_mins), m_pts), dtype=np.float64)

        for idx_n, n_min in enumerate(n_mins):
            n1 = n_min
            n2 = n_min
            chi2_draw = torch.distributions.Chi2(torch.tensor(nu_tail, dtype=torch.float64)).sample((n_trials, 1, n2, 1))
            z_norm = torch.randn((n_trials, 1, n2, 1), dtype=torch.float64)
            bulk_z = z_norm * torch.sqrt(nu_tail / chi2_draw)
            log_bulk_p = log_pdf_fn(bulk_z)

            g_mis = (
                estimate_nonlocal_dual_defensive_mis(
                    log_p_fn=log_pdf_fn,
                    x=x_t,
                    log_px=log_px,
                    alpha=alpha_t,
                    lambda_jump=lam_t,
                    eps=eps,
                    bulk_z=bulk_z,
                    log_bulk_proposal_z=log_bulk_p,
                    log_p_bulk_z=log_bulk_p,
                    n_local=n1,
                    omega=omega,
                    antithetic=True,
                    log_bulk_proposal_fn=log_pdf_fn,
                ).squeeze()
                + lambda_eps
            ).numpy()

            n_key = str(n_min)
            by_n[n_key] = {}
            for i, xv in enumerate(x_probes):
                gt = float(g_true[i])
                vals = g_mis[:, i]
                cv2_full = float(np.var(vals, ddof=1) / (gt * gt))
                blocks = vals.reshape(n_blocks, block_size)
                block_cv2 = np.var(blocks, axis=1, ddof=1) / (gt * gt)
                cv2_se = float(np.std(block_cv2, ddof=1) / np.sqrt(n_blocks))
                cv2_matrix[idx_n, i] = cv2_full
                by_n[n_key][f"x={xv:.1f}"] = {
                    "g_true": gt,
                    "cv2": cv2_full,
                    "cv2_block_se": cv2_se,
                }

        slopes: dict[str, dict[str, float]] = {}
        for i, xv in enumerate(x_probes):
            log_cv2 = np.log(cv2_matrix[:, i])
            slope, intercept = np.polyfit(log_n, log_cv2, 1)
            pred = slope * log_n + intercept
            ss_res = float(np.sum((log_cv2 - pred) ** 2))
            ss_tot = float(np.sum((log_cv2 - np.mean(log_cv2)) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
            slopes[f"x={xv:.1f}"] = {
                "log_log_slope": float(slope),
                "r2": float(r2),
            }

        output["regimes"][regime_name] = {
            "nu_tail": nu_tail,
            "by_n_min": by_n,
            "slopes": slopes,
        }

    out_path = ROOT / "results" / "revision" / "theorem1_nmin_scaling.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"Saved Theorem 1 N_min scaling audit to {out_path}")
    for regime_name, rdata in output["regimes"].items():
        print(f"\nRegime: {regime_name} (nu_tail={rdata['nu_tail']})")
        header = "N_min   | " + " | ".join(f"x={xv:4.1f} CV^2 (SE)" for xv in x_probes)
        print(header)
        for n_min in n_mins:
            row_cells = []
            for xv in x_probes:
                entry = rdata["by_n_min"][str(n_min)][f"x={xv:.1f}"]
                row_cells.append(f"{entry['cv2']:.5f} ({entry['cv2_block_se']:.5f})")
            print(f"{n_min:5d}   | " + " | ".join(row_cells))
        slope_str = ", ".join(
            f"x={xv:.1f}: slope={rdata['slopes'][f'x={xv:.1f}']['log_log_slope']:.4f} "
            f"(R^2={rdata['slopes'][f'x={xv:.1f}']['r2']:.5f})"
            for xv in x_probes
        )
        print(f"Slopes  | {slope_str}")

    return output


if __name__ == "__main__":
    run_scaling_audit()
