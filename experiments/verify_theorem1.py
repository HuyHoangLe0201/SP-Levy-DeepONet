"""Empirical verification of Theorem 1: Catastrophic tail variance explosion vs Dual-Defensive MIS."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path("C:/Users/Le Huy Hoang/.gemini/config/skills/scientific-figures-tables/scripts")))

import pub_style  # noqa: E402
from experiments import fig_utils  # noqa: E402
from src.coupling_flow import (  # noqa: E402
    compute_nd_outer_jump_rate,
    estimate_nd_nonlocal_mis,
    nd_levy_stable_c,
)
from src.levy_quadrature import (  # noqa: E402
    compute_outer_jump_rate,
    estimate_nonlocal_antithetic,
    estimate_nonlocal_dual_defensive_mis,
    estimate_nonlocal_naive,
    levy_stable_c1,
)
from src.utils import set_seed  # noqa: E402


def _make_tail_density(nu_tail: float, ell: float = 1.0):
    """Exact normalized Student-t density on R with tail |x|^{-(1 + nu_tail)}."""
    log_norm = (
        torch.lgamma(torch.tensor(0.5 * (nu_tail + 1.0), dtype=torch.float64))
        - torch.lgamma(torch.tensor(0.5 * nu_tail, dtype=torch.float64))
        - 0.5 * math.log(nu_tail * math.pi)
        - math.log(ell)
    )

    def log_pdf(z: torch.Tensor) -> torch.Tensor:
        return log_norm - 0.5 * (nu_tail + 1.0) * torch.log1p((z / ell) ** 2 / nu_tail)

    return log_pdf


def _make_nd_tail_density(dim: int, nu_tail: float, ell: float = 1.0):
    """Exact normalized multivariate Student-t density on R^d with radial decay ||x||^{-(d + nu_tail)}."""
    log_norm = (
        torch.lgamma(torch.tensor(0.5 * (float(dim) + nu_tail), dtype=torch.float64))
        - torch.lgamma(torch.tensor(0.5 * nu_tail, dtype=torch.float64))
        - 0.5 * float(dim) * math.log(nu_tail * math.pi)
        - float(dim) * math.log(ell)
    )

    def log_pdf(z: torch.Tensor) -> torch.Tensor:
        r2 = (z * z).sum(dim=-1, keepdim=True) / (ell * ell)
        return log_norm - 0.5 * (float(dim) + nu_tail) * torch.log1p(r2 / nu_tail)

    return log_pdf


def _deterministic_g_4d_radial(
    r_probes: np.ndarray,
    nu_tail: float,
    alpha: float = 1.5,
    lam: float = 0.3,
    eps: float = 0.05,
    n_budget: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 2D spherical-polar Gauss-Legendre integral for G_eps(r) and Naive CV^2(r) in R^4."""
    c4 = float(nd_levy_stable_c(torch.tensor(alpha, dtype=torch.float64), 4).item())
    lambda_eps_4d = float(
        compute_nd_outer_jump_rate(
            torch.tensor(alpha, dtype=torch.float64),
            torch.tensor(lam, dtype=torch.float64),
            eps,
            4,
        ).item()
    )
    pref = 4.0 * math.pi * lam * c4
    gl_n_rho, gl_w_rho = np.polynomial.legendre.leggauss(32)
    gl_n_th, gl_w_th = np.polynomial.legendre.leggauss(48)
    theta = 0.5 * math.pi * (gl_n_th + 1.0)
    w_th = 0.5 * math.pi * gl_w_th
    sin2_th = (np.sin(theta) ** 2)[None, :]
    cos_th = np.cos(theta)[None, :]

    cuts = [eps, 0.20, 0.80, 3.0, 12.0, 50.0, 250.0, 2000.0]
    g_out = np.zeros(len(r_probes), dtype=np.float64)
    cv2_out = np.zeros(len(r_probes), dtype=np.float64)
    exp_p = 0.5 * (4.0 + nu_tail)
    for ir, rv in enumerate(r_probes):
        r2 = rv * rv
        m1 = 0.0
        m2 = 0.0
        for a_r, b_r in zip(cuts[:-1], cuts[1:]):
            rho = (0.5 * (a_r + b_r) + 0.5 * (b_r - a_r) * gl_n_rho)[:, None]
            w_rho = (0.5 * (b_r - a_r) * gl_w_rho)[:, None]
            r_z2 = r2 + 2.0 * rv * rho * cos_th + rho * rho
            ratio = ((1.0 + r2 / nu_tail) / (1.0 + r_z2 / nu_tail)) ** exp_p
            w_kern = (rho ** (-1.0 - alpha)) * sin2_th
            m1 += pref * float(np.sum(w_rho * (ratio * w_kern) * w_th[None, :]))
            m2 += lambda_eps_4d * pref * float(np.sum(w_rho * ((ratio * ratio) * w_kern) * w_th[None, :]))
        g_out[ir] = m1
        var_one = max(m2 - m1 * m1, 0.0)
        cv2_out[ir] = (var_one / float(n_budget)) / max(m1 * m1, 1e-30)
    return g_out, cv2_out


def _deterministic_g_and_naive_cv2(
    x_probes: np.ndarray,
    log_pdf_fn,
    alpha: float,
    lam: float,
    eps: float,
    n_budget: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact G_eps(x) and exact theoretical Naive MC CV^2(x) via composite GL quadrature."""
    c1 = levy_stable_c1(torch.tensor(alpha, dtype=torch.float64)).item()
    lambda_eps = compute_outer_jump_rate(
        torch.tensor(alpha, dtype=torch.float64),
        torch.tensor(lam, dtype=torch.float64),
        eps,
    ).item()
    gl_n, gl_w = np.polynomial.legendre.leggauss(64)
    g_vals, cv2_exact = [], []
    for xv in x_probes:
        px = math.exp(log_pdf_fn(torch.tensor(xv, dtype=torch.float64)).item())
        cuts = sorted([-1200.0, -40.0, -3.0, 3.0, xv - eps, xv + eps, 40.0, 1200.0])
        m1 = 0.0
        m2 = 0.0
        for a_z, b_z in zip(cuts[:-1], cuts[1:]):
            if abs(0.5 * (a_z + b_z) - xv) < eps:
                continue
            z_pts = 0.5 * (a_z + b_z) + 0.5 * (b_z - a_z) * gl_n
            w_pts = 0.5 * (b_z - a_z) * gl_w
            pz = np.exp(log_pdf_fn(torch.tensor(z_pts, dtype=torch.float64)).numpy())
            nu = lam * c1 * (np.abs(z_pts - xv) ** (-1.0 - alpha))
            ratio = pz / px
            m1 += float(np.sum(ratio * nu * w_pts))
            # E[ (Lambda_eps * ratio)^2 ] = Lambda_eps * int ratio^2 * nu(dz)
            m2 += lambda_eps * float(np.sum((ratio ** 2) * nu * w_pts))
        g_vals.append(m1)
        var_one = max(m2 - m1 * m1, 0.0)
        cv2_exact.append((var_one / n_budget) / (m1 * m1))
    return np.asarray(g_vals, dtype=np.float64), np.asarray(cv2_exact, dtype=np.float64)


def run_regime(
    regime_name: str,
    nu_tail: float,
    x_probes: np.ndarray,
    alpha: float = 1.5,
    lam: float = 0.3,
    eps: float = 0.05,
    n_trials: int = 2500,
    n_total_budget: int = 128,
) -> list[dict[str, float | str]]:
    log_pdf_fn = _make_tail_density(nu_tail, ell=1.0)
    g_true, cv2_exact = _deterministic_g_and_naive_cv2(x_probes, log_pdf_fn, alpha, lam, eps, n_total_budget)
    lambda_eps = compute_outer_jump_rate(
        torch.tensor(alpha, dtype=torch.float64),
        torch.tensor(lam, dtype=torch.float64),
        eps,
    ).item()

    M = len(x_probes)
    x_t = torch.tensor(x_probes, dtype=torch.float64).view(1, 1, M, 1).expand(n_trials, 1, M, 1)
    log_px = log_pdf_fn(x_t)
    alpha_t = torch.full((n_trials, 1, 1, 1), alpha, dtype=torch.float64)
    lam_t = torch.full((n_trials, 1, 1, 1), lam, dtype=torch.float64)

    g_naive = estimate_nonlocal_naive(log_pdf_fn, x_t, log_px, alpha_t, lam_t, eps, n_samples=n_total_budget).squeeze() + lambda_eps
    g_anti = estimate_nonlocal_antithetic(log_pdf_fn, x_t, log_px, alpha_t, lam_t, eps, n_samples=n_total_budget).squeeze() + lambda_eps

    n1 = n_total_budget // 2
    n2 = n_total_budget // 2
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
            omega=0.5,
            antithetic=True,
            log_bulk_proposal_fn=log_pdf_fn,
        ).squeeze()
        + lambda_eps
    )

    rows = []
    for i, xv in enumerate(x_probes):
        gt = g_true[i]
        cv2_naive = float(g_naive[:, i].var(unbiased=True).item()) / (gt * gt)
        cv2_anti = float(g_anti[:, i].var(unbiased=True).item()) / (gt * gt)
        cv2_mis = float(g_mis[:, i].var(unbiased=True).item()) / (gt * gt)
        rows.append(
            {
                "regime": regime_name,
                "nu_tail": nu_tail,
                "x": float(xv),
                "g_true": float(gt),
                "cv2_naive_exact": float(cv2_exact[i]),
                "cv2_naive": cv2_naive,
                "cv2_antithetic": cv2_anti,
                "cv2_mis": cv2_mis,
            }
        )
    return rows


def _bootstrap_cv2_ci(
    g_samples: np.ndarray,
    g_true: np.ndarray,
    n_boot: int = 250,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray]:
    """Non-parametric bootstrap 95% confidence bounds for CV^2 across M probe radii."""
    n_trials, n_pts = g_samples.shape
    rng = np.random.default_rng(seed)
    boot_cv2 = np.empty((n_boot, n_pts), dtype=np.float64)
    gt2 = np.maximum(g_true * g_true, 1e-30)
    for b in range(n_boot):
        idx = rng.integers(0, n_trials, size=n_trials)
        boot_cv2[b] = np.var(g_samples[idx], axis=0, ddof=1) / gt2
    return np.percentile(boot_cv2, 2.5, axis=0), np.percentile(boot_cv2, 97.5, axis=0)


def _eval_1d_trials_matrix(
    nu_tail: float,
    x_probes: np.ndarray,
    alpha: float = 1.5,
    lam: float = 0.3,
    eps: float = 0.05,
    n_trials: int = 2500,
    n_total_budget: int = 128,
    omega: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate (n_trials, M) G_eps matrices for naive, antithetic, and Dual-Defensive MIS."""
    log_pdf_fn = _make_tail_density(nu_tail, ell=1.0)
    g_true, _ = _deterministic_g_and_naive_cv2(x_probes, log_pdf_fn, alpha, lam, eps, n_total_budget)
    lambda_eps = compute_outer_jump_rate(
        torch.tensor(alpha, dtype=torch.float64),
        torch.tensor(lam, dtype=torch.float64),
        eps,
    ).item()
    M = len(x_probes)
    x_t = torch.tensor(x_probes, dtype=torch.float64).view(1, 1, M, 1).expand(n_trials, 1, M, 1)
    log_px = log_pdf_fn(x_t)
    alpha_t = torch.full((n_trials, 1, 1, 1), alpha, dtype=torch.float64)
    lam_t = torch.full((n_trials, 1, 1, 1), lam, dtype=torch.float64)

    g_naive = (estimate_nonlocal_naive(log_pdf_fn, x_t, log_px, alpha_t, lam_t, eps, n_samples=n_total_budget).squeeze(-1).squeeze(1) + lambda_eps).numpy()
    g_anti = (estimate_nonlocal_antithetic(log_pdf_fn, x_t, log_px, alpha_t, lam_t, eps, n_samples=n_total_budget).squeeze(-1).squeeze(1) + lambda_eps).numpy()

    n2 = max(2, int(round(omega * n_total_budget))) if omega > 0.0 else 0
    n1 = max(2, n_total_budget - n2)
    if omega <= 0.0:
        g_mis = g_anti.copy()
    else:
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
            ).squeeze(-1).squeeze(1)
            + lambda_eps
        ).numpy()
    return g_true, g_naive, g_anti, g_mis


def _eval_4d_scaling(
    r4_probes: np.ndarray,
    nu_tail: float = 1.5,
    alpha: float = 1.5,
    lam: float = 0.3,
    eps: float = 0.05,
    n_trials: int = 5000,
    n_budget: int = 128,
) -> dict[str, np.ndarray]:
    """Run real 4D Theorem 1 comparison with 2D spherical GL exact G_eps & CV^2 cross-check."""
    d = 4
    log_pdf_4d = _make_nd_tail_density(d, nu_tail, ell=1.0)
    g4_true, cv2_4d_exact = _deterministic_g_4d_radial(r4_probes, nu_tail=nu_tail, alpha=alpha, lam=lam, eps=eps, n_budget=n_budget)
    lambda_eps_4d = float(
        compute_nd_outer_jump_rate(
            torch.tensor(alpha, dtype=torch.float64),
            torch.tensor(lam, dtype=torch.float64),
            eps,
            d,
        ).item()
    )

    M = len(r4_probes)
    x_np = np.zeros((M, d), dtype=np.float64)
    x_np[:, 0] = r4_probes
    chunk = 500
    n1 = n_budget // 2
    n2 = n_budget - n1

    g_naive_l, g_anti_l, g_mis_l = [], [], []
    for start in range(0, n_trials, chunk):
        bs = min(chunk, n_trials - start)
        x_t = torch.tensor(x_np, dtype=torch.float64).view(1, 1, M, d).expand(bs, 1, M, d)
        log_px = log_pdf_4d(x_t)
        al_t = torch.full((bs, 1, 1, 1), alpha, dtype=torch.float64)
        la_t = torch.full((bs, 1, 1, 1), lam, dtype=torch.float64)

        # Dummy bulk unused when mode != 'mis'
        b_dum = torch.zeros((bs, 1, 2, d), dtype=torch.float64)
        lb_dum = torch.zeros((bs, 1, 2, 1), dtype=torch.float64)

        gn = estimate_nd_nonlocal_mis(
            log_pdf_4d, x_t, log_px, al_t, la_t, eps, d,
            b_dum, lb_dum, lb_dum, n_local=n_budget, omega=0.0, antithetic=False, mode="naive",
        ).squeeze(-1).squeeze(1) + lambda_eps_4d
        ga = estimate_nd_nonlocal_mis(
            log_pdf_4d, x_t, log_px, al_t, la_t, eps, d,
            b_dum, lb_dum, lb_dum, n_local=n_budget, omega=0.0, antithetic=True, mode="antithetic",
        ).squeeze(-1).squeeze(1) + lambda_eps_4d

        chi2_d = torch.distributions.Chi2(torch.tensor(nu_tail, dtype=torch.float64)).sample((bs, 1, n2, 1))
        bulk_z = torch.randn((bs, 1, n2, d), dtype=torch.float64) * torch.sqrt(nu_tail / chi2_d)
        log_bz = log_pdf_4d(bulk_z)
        gm = estimate_nd_nonlocal_mis(
            log_pdf_4d, x_t, log_px, al_t, la_t, eps, d,
            bulk_z, log_bz, log_bz, n_local=n1, omega=0.5, antithetic=True, mode="mis",
            log_bulk_proposal_fn=log_pdf_4d,
        ).squeeze(-1).squeeze(1) + lambda_eps_4d

        g_naive_l.append(gn.numpy())
        g_anti_l.append(ga.numpy())
        g_mis_l.append(gm.numpy())

    g_naive = np.concatenate(g_naive_l, axis=0)
    g_anti = np.concatenate(g_anti_l, axis=0)
    g_mis = np.concatenate(g_mis_l, axis=0)

    # Cross-check 4D quadrature G_eps against 10,000-replicate MIS empirical mean at r=4.8..10.0
    rel_diff_max = float(np.max(np.abs(np.mean(g_mis, axis=0) - g4_true) / g4_true))
    print(f"[Fig 2 / 4D Verify] Max rel diff 2500-trial 4D MIS mean vs 2D polar GL quadrature: {rel_diff_max:.4e}", flush=True)

    gt2 = g4_true * g4_true
    cv2_n = np.var(g_naive, axis=0, ddof=1) / gt2
    cv2_a = np.var(g_anti, axis=0, ddof=1) / gt2
    cv2_m = np.var(g_mis, axis=0, ddof=1) / gt2
    ci_n_lo, ci_n_hi = _bootstrap_cv2_ci(g_naive, g4_true, seed=201)
    ci_a_lo, ci_a_hi = _bootstrap_cv2_ci(g_anti, g4_true, seed=202)
    ci_m_lo, ci_m_hi = _bootstrap_cv2_ci(g_mis, g4_true, seed=203)
    return {
        "r4_probes": r4_probes,
        "g4_true": g4_true,
        "cv2_4d_exact": cv2_4d_exact,
        "cv2_4d_naive": cv2_n,
        "cv2_4d_anti": cv2_a,
        "cv2_4d_mis": cv2_m,
        "ci4_naive_lo": ci_n_lo, "ci4_naive_hi": ci_n_hi,
        "ci4_anti_lo": ci_a_lo, "ci4_anti_hi": ci_a_hi,
        "ci4_mis_lo": ci_m_lo, "ci4_mis_hi": ci_m_hi,
    }


def _compute_or_load_fig2_cache(cache_path: Path, x_probes: np.ndarray) -> dict[str, np.ndarray]:
    if cache_path.exists():
        cd_chk = dict(np.load(cache_path))
        if "cv2_phase" in cd_chk and "duf_rat_naive" in cd_chk:
            print(f"[Fig 2] Loaded plot cache from {cache_path}", flush=True)
            return cd_chk

    print("[Fig 2] Computing 1D/4D Monte Carlo replicate distributions & (omega, alpha) 2D phase grid...", flush=True)
    set_seed(42)
    # 1D Duffing far-tail replicate arrays at |x|=12 (2500 trials) + core-vs-tail ratios
    x_far = np.array([12.0], dtype=np.float64)
    g_far, gn_far, ga_far, gm_far = _eval_1d_trials_matrix(3.5, x_far, alpha=1.5, lam=0.3, eps=0.05, n_trials=2500, n_total_budget=128, omega=0.5)
    lam_eps_1d = float(
        compute_outer_jump_rate(
            torch.tensor(1.5, dtype=torch.float64),
            torch.tensor(0.3, dtype=torch.float64),
            0.05,
        ).item()
    )

    cdict: dict[str, np.ndarray] = {
        "g_far_12": g_far,
        "lam_eps_1d": np.array([lam_eps_1d], dtype=np.float64),
        "duf_rat_naive": (gn_far[:, 0] / g_far[0]),
        "duf_rat_anti": (ga_far[:, 0] / g_far[0]),
        "duf_rat_mis": (gm_far[:, 0] / g_far[0]),
    }

    # 4D verification across r in [0.5, 10.0]
    r4_probes = np.geomspace(0.5, 10.0, 15)
    d4 = _eval_4d_scaling(r4_probes, nu_tail=1.5, alpha=1.5, lam=0.3, eps=0.05, n_trials=5000, n_budget=128)
    cdict.update(d4)

    # 2D (omega, alpha) phase grid at |x|=12 on Duffing (nu_tail = alpha + 2)
    alpha_2d = np.linspace(1.15, 1.90, 9)
    omega_2d = np.linspace(0.02, 0.96, 13)
    cv2_phase = np.empty((len(alpha_2d), len(omega_2d)), dtype=np.float64)
    for ia, alv in enumerate(alpha_2d):
        nu_cur = float(alv + 2.0)
        for iw, omv in enumerate(omega_2d):
            gt_s, _, _, gm_s = _eval_1d_trials_matrix(
                nu_cur, x_far, alpha=float(alv), lam=0.3, eps=0.05,
                n_trials=2500, n_total_budget=128, omega=float(omv),
            )
            cv2_phase[ia, iw] = float(np.var(gm_s[:, 0], ddof=1) / (gt_s[0] ** 2))
    cdict["alpha_2d"] = alpha_2d
    cdict["omega_2d"] = omega_2d
    cdict["cv2_phase"] = cv2_phase

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **cdict)
    print(f"[Fig 2] Saved plot cache to {cache_path}", flush=True)
    return cdict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    set_seed(42)
    out_dir = ROOT / "results" / "milestone1"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "theorem1_variance.csv"
    cache_path = ROOT / "results" / "revision" / "_plot_cache" / "fig2_theorem1_cache.npz"
    x_probes = np.geomspace(0.5, 12.0, 18)

    if args.plot_only and csv_path.exists():
        rows_ou: list[dict[str, float | str]] = []
        rows_duffing: list[dict[str, float | str]] = []
        with csv_path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                parsed = {
                    "regime": r["regime"],
                    "nu_tail": float(r["nu_tail"]),
                    "x": float(r["x"]),
                    "g_true": float(r["g_true"]),
                    "cv2_naive_exact": float(r["cv2_naive_exact"]),
                    "cv2_naive": float(r["cv2_naive"]),
                    "cv2_antithetic": float(r["cv2_antithetic"]),
                    "cv2_mis": float(r["cv2_mis"]),
                }
                if str(r["regime"]).startswith("OU"):
                    rows_ou.append(parsed)
                else:
                    rows_duffing.append(parsed)
    else:
        rows_ou = run_regime("OU (gamma=1, kappa=1.5)", nu_tail=1.5, x_probes=x_probes)
        rows_duffing = run_regime("Duffing (gamma=3, kappa=3.5)", nu_tail=3.5, x_probes=x_probes)
        all_rows = rows_ou + rows_duffing
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    cd = _compute_or_load_fig2_cache(cache_path, x_probes)

    # --- Bespoke 4-Panel Asymmetric Applied-Math Plate (6.50 x 3.92 in) ---
    import matplotlib.patheffects as pe
    import matplotlib.ticker as mticker
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    from matplotlib.lines import Line2D
    from scipy.ndimage import gaussian_filter1d

    fig, _dummy_ax, pal = fig_utils.make_paper_figure(
        nrows=1, ncols=1, aspect=0.603, style_fn=pub_style.apply_pub_style
    )
    fig.clf()
    fig.set_layout_engine(None)
    fig.set_size_inches(fig_utils.PAPER_WIDTH_IN, fig_utils.PAPER_WIDTH_IN * 0.603)

    gs_rows = GridSpec(
        2, 1, figure=fig,
        left=0.082, right=0.925, top=0.920, bottom=0.105,
        height_ratios=[1.12, 1.00], hspace=0.42,
    )
    gs_top = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_rows[0], width_ratios=[1.04, 1.48], wspace=0.34)
    gs_b_split = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_top[1], width_ratios=[1.0, 1.0], wspace=0.08)
    gs_bot = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_rows[1], width_ratios=[1.15, 1.05], wspace=0.30)

    ax_a = fig.add_subplot(gs_top[0])
    ax_b1 = fig.add_subplot(gs_b_split[0])
    ax_b4 = fig.add_subplot(gs_b_split[1], sharey=ax_b1)
    ax_c = fig.add_subplot(gs_bot[0])
    ax_d = fig.add_subplot(gs_bot[1])

    for ax_cur in (ax_a, ax_b1, ax_b4, ax_c, ax_d):
        ax_cur.tick_params(colors="#000000", which="both", labelsize=6.8)
        ax_cur.xaxis.label.set_size(7.8)
        ax_cur.yaxis.label.set_size(7.8)
        ax_cur.title.set_size(8.1)
        ax_cur.title.set_color("#000000")

    # -------------------------------------------------------------------------
    # Panel (a): Spatial Anatomy of Pre-Jump Integrand vs MIS Proposal (x = 8.0)
    # -------------------------------------------------------------------------
    x_ana = 8.0
    nu_ana, al_ana, lam_ana, eps_ana = 3.5, 1.5, 0.3, 0.05
    log_pdf_ana = _make_tail_density(nu_ana, ell=1.0)
    z_g = np.linspace(-3.2, 10.6, 520)
    z_t = torch.tensor(z_g, dtype=torch.float64)
    pz_g = torch.exp(log_pdf_ana(z_t)).numpy()
    px_ana = math.exp(log_pdf_ana(torch.tensor(x_ana, dtype=torch.float64)).item())
    c1_ana = float(levy_stable_c1(torch.tensor(al_ana, dtype=torch.float64)).item())
    lam_eps_ana = float(compute_outer_jump_rate(torch.tensor(al_ana, dtype=torch.float64), torch.tensor(lam_ana, dtype=torch.float64), eps_ana).item())

    dist_g = np.abs(z_g - x_ana)
    mask_sing = dist_g <= eps_ana
    nu_g = np.where(mask_sing, np.nan, lam_ana * c1_ana * (np.maximum(dist_g, eps_ana) ** (-1.0 - al_ana)))
    integrand_j = (pz_g / px_ana) * nu_g
    q_naive = nu_g  # Lambda_eps * nu_tilde = nu
    q_mis = 0.5 * nu_g + 0.5 * lam_eps_ana * pz_g
    w_core = (0.5 * lam_eps_ana * pz_g) / np.maximum(q_mis, 1e-30)

    ax_a.fill_between(z_g, 1e-5, np.nan_to_num(integrand_j, nan=1e-5), color="#E2E8F0", alpha=0.80, lw=0, zorder=1)
    ax_a.semilogy(z_g, q_naive, color="#64748B", ls="--", lw=1.15, label=r"Single-channel $\nu_\varepsilon$", zorder=3)
    (l_qm,) = ax_a.semilogy(z_g, q_mis, color="#0072B2", ls="-", lw=1.75, label=r"MIS proposal $\Lambda_\varepsilon q_x$", zorder=5)
    l_qm.set_path_effects([pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()])
    ax_a.semilogy(z_g, integrand_j, color="#000000", ls="-", lw=1.25, label=r"Target $\mathcal{J}(z \mid x)$", zorder=6)
    ax_a.axvline(x_ana, color="#94A3B8", ls=":", lw=0.75, zorder=2)

    ax_a_w = ax_a.twinx()
    ax_a_w.plot(z_g, w_core, color="#009E73", ls=":", lw=1.25, zorder=4)
    ax_a_w.set_ylim(-0.06, 1.68)
    ax_a_w.set_yticks([0.0, 1.0])
    ax_a_w.tick_params(axis="y", labelsize=6.0, colors="#000000", pad=1.5, length=2.2)
    ax_a_w.spines["top"].set_visible(False)
    ax_a_w.spines["left"].set_visible(False)
    ax_a_w.set_ylabel(r"$\mathcal{W}_{\mathrm{core}}$", fontsize=7.0, labelpad=1.5, color="#000000")

    ax_a.set_xlim(-3.2, 10.6)
    ax_a.set_ylim(5e-5, 2.2e3)
    ax_a.set_yticks([1e-4, 1e-1, 1e2])
    ax_a.set_xticks([-2, 0, 4, 8])
    ax_a.set_xlabel(r"Target state $z$ (probe $x = 8$)")
    ax_a.set_ylabel("Density / integrand")
    ax_a.set_title(r"Bimodal integrand anatomy ($x=8$)", pad=5, color="#000000")
    ax_a.legend(loc="upper left", frameon=False, fontsize=5.3, handlelength=1.35, handletextpad=0.3, borderaxespad=0.2)
    ax_a.text(0.0, 0.012, "Origin core", fontsize=5.6, color="#000000", ha="center", va="center")
    ax_a.text(8.22, 340.0, r"$x\pm\varepsilon$", fontsize=5.5, color="#000000", ha="left", va="center")
    fig_utils.add_panel_tag(ax_a, label="(a)", x=-0.22, y=1.14)

    # -------------------------------------------------------------------------
    # Panel (b): Side-by-Side 1D (OU & Duffing) and 4D Variance Scaling
    # -------------------------------------------------------------------------
    xs = np.array([float(r["x"]) for r in rows_duffing])
    ou_naive = np.array([float(r["cv2_naive"]) for r in rows_ou])
    ou_exact = np.array([float(r["cv2_naive_exact"]) for r in rows_ou])
    ou_mis = np.array([float(r["cv2_mis"]) for r in rows_ou])
    duf_naive = np.array([float(r["cv2_naive"]) for r in rows_duffing])
    duf_exact = np.array([float(r["cv2_naive_exact"]) for r in rows_duffing])
    duf_mis = np.array([float(r["cv2_mis"]) for r in rows_duffing])

    for ax_s in (ax_b1, ax_b4):
        ax_s.axhline(1.0, color="#64748B", ls=":", lw=0.75, zorder=1)
        ax_s.set_ylim(2.0e-6, 35.0)
        ax_s.set_yscale("log")
        ax_s.set_xscale("log")

    # Left sub-axis: 1D OU & Duffing
    ax_b1.loglog(xs, duf_exact, color="#000000", ls=":", lw=1.10, label="Exact theory", zorder=5)
    ax_b1.loglog(xs, ou_exact, color="#475569", ls=":", lw=1.00, zorder=5)
    ax_b1.loglog(xs, duf_naive, color="#57606A", ls="--", lw=1.05, marker="o", ms=2.2, mfc="white", label="Naive MC", zorder=4)
    ax_b1.loglog(xs, ou_naive, color="#D97706", ls="-.", lw=1.05, marker="s", ms=2.1, mfc="white", label="OU Naive / Anti.", zorder=4)
    (l_bm1,) = ax_b1.loglog(xs, duf_mis, color="#0072B2", ls="-", lw=1.80, marker="^", ms=2.8, label="MIS (Duffing / 4D)", zorder=7)
    l_bm1.set_path_effects([pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()])
    ax_b1.loglog(xs, ou_mis, color="#009E73", ls="-", lw=1.35, marker="d", ms=2.4, label="MIS (OU)", zorder=6)
    ax_b1.set_xlim(0.45, 14.5)
    ax_b1.set_yticks([1e-4, 1e-2, 1e0])
    ax_b1.set_xlabel(r"1D radius $|x|$")
    ax_b1.set_ylabel(r"Normalized variance $\mathrm{CV}^2$")
    ax_b1.set_title(r"1D ($\gamma=1, 3$)", pad=4, fontsize=7.6, color="#000000")
    ax_b1.text(0.52, 2.2, r"$\mathrm{CV}^2=1$", fontsize=5.4, color="#000000", ha="left")
    ax_b1.text(5.0, 0.35, r"$|x|^{5.2}$", fontsize=5.5, color="#000000", ha="right")
    ax_b1.text(8.8, 0.0020, r"$|x|^{2.5}$", fontsize=5.5, color="#000000", ha="center")
    fig_utils.add_panel_tag(ax_b1, label="(b)", x=-0.28, y=1.14)

    # Right sub-axis: 4D scaling + 95% bootstrap CI ribbon
    r4 = cd["r4_probes"]
    ax_b4.fill_between(r4, cd["ci4_mis_lo"], cd["ci4_mis_hi"], color="#0072B2", alpha=0.18, lw=0, zorder=2)
    ax_b4.loglog(r4, cd["cv2_4d_exact"], color="#000000", ls=":", lw=1.15, zorder=5)
    ax_b4.loglog(r4, cd["cv2_4d_naive"], color="#57606A", ls="--", lw=1.05, marker="o", ms=2.2, mfc="white", zorder=4)
    ax_b4.loglog(r4, cd["cv2_4d_anti"], color="#D97706", ls="-.", lw=1.05, marker="s", ms=2.1, mfc="white", zorder=4)
    (l_bm4,) = ax_b4.loglog(r4, cd["cv2_4d_mis"], color="#0072B2", ls="-", lw=1.80, marker="^", ms=2.8, zorder=7)
    l_bm4.set_path_effects([pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()])
    ax_b4.set_xlim(0.45, 11.8)
    ax_b4.tick_params(labelleft=False)
    ax_b4.set_xlabel(r"4D radius $\|x\|_2$")
    ax_b4.set_title(r"4D ($\mathbb{R}^4,\,\kappa=1.5$)", pad=4, fontsize=7.6, color="#000000")
    ax_b4.text(6.4, 0.25, r"$\|x\|_2^{5.5}$", fontsize=5.5, color="#000000", ha="left")
    ax_b4.text(4.8, 3.0e-5, r"$\mathcal{O}(1)$ MIS", fontsize=5.5, color="#000000", ha="center")

    nmin_json = ROOT / "results" / "revision" / "theorem1_nmin_scaling.json"
    if nmin_json.exists():
        import json as _json
        nd = _json.loads(nmin_json.read_text(encoding="utf-8"))
        ns = np.array(nd["config"]["n_mins"], dtype=np.float64)
        cv_ou_n = np.array([nd["regimes"]["1D_Linear_OU"]["by_n_min"][str(int(n))]["x=12.0"]["cv2"] for n in ns], dtype=np.float64)
        cv_duf_n = np.array([nd["regimes"]["1D_Quartic_Duffing"]["by_n_min"][str(int(n))]["x=12.0"]["cv2"] for n in ns], dtype=np.float64)
        ax_ins = ax_b4.inset_axes([0.19, 0.62, 0.45, 0.32])
        ax_ins.patch.set_facecolor("white")
        ax_ins.patch.set_alpha(0.96)
        for sp in ax_ins.spines.values():
            sp.set_color("#64748B")
            sp.set_linewidth(0.45)
        ax_ins.loglog(ns, cv_duf_n[0] * (ns[0] / ns), color="#000000", ls=":", lw=0.95, zorder=3)
        ax_ins.loglog(ns, cv_duf_n, color="#0072B2", ls="-", lw=1.05, marker="^", ms=2.1, zorder=5)
        ax_ins.loglog(ns, cv_ou_n, color="#009E73", ls="-", lw=1.00, marker="d", ms=1.9, zorder=4)
        ax_ins.set_xlim(6.5, 160.0)
        ax_ins.set_ylim(2.8e-5, 2.5e-3)
        ax_ins.set_xticks([8, 32, 128])
        ax_ins.set_xticklabels(["8", "32", "128"], fontsize=4.3)
        ax_ins.set_yticks([1e-4, 1e-3])
        ax_ins.set_yticklabels([r"$10^{-4}$", r"$10^{-3}$"], fontsize=4.3)
        ax_ins.minorticks_off()
        ax_ins.tick_params(axis="both", which="major", pad=1.0, length=1.6, colors="#000000")
        ax_ins.set_title(r"$N_{\min}^{-1}$ ($|x|{=}12$)", fontsize=4.7, pad=1.5, color="#000000")
        ax_ins.text(28.0, 6.2e-4, r"$\propto N_{\min}^{-1}$", fontsize=4.4, color="#000000", ha="left", va="bottom")

    h_b_leg = [
        Line2D([0], [0], color="#000000", ls=":", lw=1.15, label="Theory"),
        Line2D([0], [0], color="#57606A", ls="--", lw=1.05, marker="o", ms=2.2, mfc="white", label="Naive"),
        Line2D([0], [0], color="#D97706", ls="-.", lw=1.05, marker="s", ms=2.1, mfc="white", label="Anti./OU"),
        Line2D([0], [0], color="#0072B2", ls="-", lw=1.70, marker="^", ms=2.6, label="MIS"),
        Line2D([0], [0], color="#009E73", ls="-", lw=1.35, marker="d", ms=2.3, label="MIS (OU)"),
    ]
    ax_b1.legend(handles=h_b_leg, loc="lower left", ncol=2, frameon=False, fontsize=4.6, handlelength=1.0, columnspacing=0.40, handletextpad=0.22, borderpad=0.10)

    # -------------------------------------------------------------------------
    # Panel (c): Empirical 2,500-Replicate Density & Outlier Rug at |x| = 12
    # -------------------------------------------------------------------------
    r_naive = np.clip(cd["duf_rat_naive"], 0.74, 38.0)
    r_anti = np.clip(cd["duf_rat_anti"], 0.74, 38.0)
    r_mis = np.clip(cd["duf_rat_mis"], 0.74, 38.0)
    lam_over_g = float(cd["lam_eps_1d"][0] / cd["g_far_12"][0])

    edges_l = np.linspace(math.log10(0.75), math.log10(36.0), 90)
    mids_l = 0.5 * (edges_l[:-1] + edges_l[1:])
    mids_r = 10.0 ** mids_l
    dx_l = float(edges_l[1] - edges_l[0])

    for arr_r, col_r, ls_r, lw_r, lbl_r, z_r, do_fill in [
        (r_naive, "#57606A", "--", 1.25, f"Naive (SD={np.std(r_naive):.2f})", 4, False),
        (r_anti, "#D97706", "-.", 1.15, f"Antithetic (SD={np.std(r_anti):.2f})", 5, False),
        (r_mis, "#0072B2", "-", 1.75, f"MIS (SD={np.std(r_mis):.3f})", 7, True),
    ]:
        h_cnt, _ = np.histogram(np.log10(arr_r), bins=edges_l)
        dens = h_cnt / (len(arr_r) * dx_l)
        dens_sm = gaussian_filter1d(dens, sigma=0.75 if do_fill else 1.2)
        dens_norm = dens_sm / max(float(np.max(dens_sm)), 1e-12)
        if do_fill:
            ax_c.fill_between(mids_r, 0.0, dens_norm, color=col_r, alpha=0.20, lw=0, zorder=z_r - 1)
        (l_d,) = ax_c.plot(mids_r, dens_norm, color=col_r, ls=ls_r, lw=lw_r, label=lbl_r, zorder=z_r)
        if do_fill:
            l_d.set_path_effects([pe.Stroke(linewidth=2.5, foreground="white"), pe.Normal()])

    # Outlier rug tracks along y < 0 exposing rare 5x..35x spikes
    out_n = r_naive[r_naive > 1.35]
    out_a = r_anti[r_anti > 1.35]
    ax_c.plot(out_n, np.full_like(out_n, -0.065), "|", color="#57606A", ms=4.0, mew=0.65, alpha=0.60, zorder=4)
    ax_c.plot(out_a, np.full_like(out_a, -0.125), "|", color="#D97706", ms=4.0, mew=0.65, alpha=0.60, zorder=4)
    ax_c.axhline(0.0, color="#000000", lw=0.55, zorder=2)
    ax_c.axvline(1.0, color="#000000", ls="-", lw=0.80, zorder=3)
    ax_c.axvline(lam_over_g, color="#64748B", ls=":", lw=0.85, zorder=3)

    ax_c.set_xscale("log")
    ax_c.set_xlim(0.75, 36.0)
    ax_c.set_ylim(-0.18, 1.24)
    ax_c.set_yticks([0.0, 0.5, 1.0])
    ax_c.xaxis.set_major_locator(mticker.FixedLocator([0.8, 1.0, 2.0, 5.0, 12.0, 30.0]))
    ax_c.xaxis.set_major_formatter(mticker.FixedFormatter(["0.8", "1", "2", "5", "12", "30"]))
    ax_c.xaxis.set_minor_locator(mticker.NullLocator())
    ax_c.set_xlabel(r"Normalized draw $\widehat{G}_\varepsilon / G_\varepsilon$ ($|x|=12$, $2{,}500$ trials)")
    ax_c.set_ylabel("Peak-normalized PDF")
    ax_c.set_title("Empirical tail-draw distribution & outlier rug", pad=5, color="#000000")
    ax_c.legend(loc="upper right", frameon=False, fontsize=5.3, handlelength=1.35, handletextpad=0.3)
    ax_c.annotate(
        r"$\Lambda_\varepsilon/G_\varepsilon$",
        xy=(lam_over_g, 1.02),
        xytext=(1.22, 1.09),
        arrowprops={"arrowstyle": "-|>,head_length=0.25,head_width=0.14", "color": "#000000", "lw": 0.70},
        fontsize=5.3,
        color="#000000",
        ha="left",
        va="center",
    )
    ax_c.text(10.0, 0.08, "Rare core hits (rug)", fontsize=5.4, color="#000000", ha="center", va="bottom")
    fig_utils.add_panel_tag(ax_c, label="(c)", x=-0.18, y=1.14)

    # -------------------------------------------------------------------------
    # Panel (d): 2D Iso-Variance Phase Diagram log10 CV^2(omega, alpha)
    # -------------------------------------------------------------------------
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    om2 = cd["omega_2d"]
    al2 = cd["alpha_2d"]
    log_cv2 = np.log10(np.maximum(cd["cv2_phase"], 1e-6))
    OM, AL = np.meshgrid(om2, al2)

    lvl_fill = np.linspace(-4.2, -1.6, 14)
    cf_ph = ax_d.contourf(OM, AL, np.clip(log_cv2, -4.2, -1.6), levels=lvl_fill, cmap="YlGnBu_r", extend="max", alpha=0.54, zorder=0)
    cs_ph = ax_d.contour(OM, AL, log_cv2, levels=[-3.9, -3.7, -3.5, -3.1], colors="#1E293B", linestyles="-", linewidths=0.60, alpha=0.68, zorder=2)
    txt_ph = ax_d.clabel(
        cs_ph,
        inline=True,
        fontsize=5.2,
        fmt="%.1f",
        colors="#000000",
        manual=[(0.68, 1.56), (0.68, 1.39), (0.68, 1.21), (0.88, 1.38)],
    )
    fig_utils.upright_clabels(txt_ph)
    for t_c in txt_ph:
        t_c.set_rotation(0.0)
        t_c.set_path_effects([pe.Stroke(linewidth=1.8, foreground="white"), pe.Normal()])

    divider_d = make_axes_locatable(ax_d)
    cax_d = divider_d.append_axes("right", size="4.2%", pad=0.06)
    cb_d = fig.colorbar(cf_ph, cax=cax_d, ticks=[-4.0, -3.0, -2.0])
    cb_d.ax.set_yticklabels(["-4", "-3", "-2"], fontsize=5.6, color="#000000")
    cb_d.ax.tick_params(length=2.2, pad=1.5, colors="#000000")
    cb_d.outline.set_linewidth(0.55)
    cb_d.set_label(r"$\log_{10}\mathrm{CV}^2$", fontsize=6.4, color="#000000", labelpad=2.0)

    # Empirical minimum-variance ridge omega*(alpha) across tested omega
    om_opt = om2[np.argmin(log_cv2, axis=1)]
    ax_d.plot(om_opt, al2, color="#000000", ls="--", lw=1.15, marker="o", ms=2.3, mfc="white", label=r"Optimum $\omega^\star(\alpha)$", zorder=5)
    ax_d.axvline(0.50, color="#0072B2", ls=":", lw=1.20, label=r"Fixed $\omega=0.50$", zorder=4)

    ax_d.set_xlim(float(om2.min()), float(om2.max()))
    ax_d.set_ylim(float(al2.min()), float(al2.max()))
    ax_d.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
    ax_d.set_yticks([1.2, 1.5, 1.8])
    ax_d.set_xlabel(r"Defensive bulk share $\omega$")
    ax_d.set_ylabel(r"Stability index $\alpha$")
    ax_d.set_title(r"Phase diagram $\log_{10}\mathrm{CV}^2(|x|=12)$", pad=5, color="#000000")
    leg_d2 = ax_d.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.92, fontsize=5.1, handlelength=1.35, handletextpad=0.3)
    leg_d2.get_frame().set_linewidth(0.45)
    fig_utils.add_panel_tag(ax_d, label="(d)", x=-0.18, y=1.14)

    pub_style.save_pub_figure(fig, str(out_dir / "fig2_theorem1_variance"))
    plt.close(fig)

    print("Theorem 1 verification saved to:", csv_path)
    print(f"OU x={x_probes[-1]:.1f} -> CV2 Naive={rows_ou[-1]['cv2_naive']:.2e}, MIS={rows_ou[-1]['cv2_mis']:.2e}")
    print(f"Duffing x={x_probes[-1]:.1f} -> CV2 Naive={rows_duffing[-1]['cv2_naive']:.2e}, MIS={rows_duffing[-1]['cv2_mis']:.2e}")


if __name__ == "__main__":
    main()
