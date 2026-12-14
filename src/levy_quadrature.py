"""Dual-Defensive Singularity-Split MIS Quadrature for 1D symmetric alpha-stable Levy operators."""

from __future__ import annotations

import math
from typing import Callable

import torch


def levy_stable_c1(alpha: torch.Tensor) -> torch.Tensor:
    """Exact 1D symmetric alpha-stable Levy constant C_{1,alpha} = Gamma(1+alpha)*sin(pi*alpha/2)/pi.

    Smoothly vanishes at alpha = 2.0 (clamped at 0 to prevent float32 sin(pi) roundoff < 0).
    """
    return (torch.exp(torch.lgamma(1.0 + alpha)) * torch.sin(0.5 * math.pi * alpha) / math.pi).clamp_min(0.0)


def compute_effective_diffusion(
    D: torch.Tensor,
    alpha: torch.Tensor,
    lambda_jump: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Compute effective diffusion D_eff = D + lambda_jump * int_{|y|<=eps} y^2 nu(dy).

    Note: In the PIDE convention d_t p = -d_x(f p) + 0.5 * d_xx(D p) + I_nu[p],
    the small-jump Taylor term is (1/2) * (int_{|y|<=eps} y^2 nu(dy)) * d_xx p.
    Using torch.sinc((2 - alpha)/2) makes the formula smooth and exact at alpha == 2.0:
      C_{1,alpha} / (2 - alpha) * 2 * eps^{2 - alpha}
        = Gamma(1 + alpha) * sinc((2 - alpha)/2) * eps^{2 - alpha}.
    """
    small_jump_var = (
        lambda_jump
        * torch.exp(torch.lgamma(1.0 + alpha))
        * torch.sinc(0.5 * (2.0 - alpha))
        * (eps ** (2.0 - alpha))
    )
    return D + small_jump_var


def compute_outer_jump_rate(
    alpha: torch.Tensor,
    lambda_jump: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Compute total outer jump rate Lambda_eps = lambda_jump * int_{|y|>eps} nu(dy)."""
    c1 = levy_stable_c1(alpha)
    return (2.0 * lambda_jump * c1 / alpha) * (eps ** (-alpha))


def log_normalized_outer_jump_density(
    y: torch.Tensor,
    alpha: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Log density of normalized outer jump measure nu_tilde_eps(y) = (alpha/2)*eps^alpha*|y|^{-(1+alpha)}."""
    abs_y = y.abs().clamp_min(eps)
    return math.log(0.5) + torch.log(alpha) + alpha * math.log(eps) - (1.0 + alpha) * torch.log(abs_y)


def _sample_stratified_pareto_radii(
    shape_prefix: tuple[int, ...],
    n_pairs: int,
    alpha: torch.Tensor,
    eps: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Sample stratified positive jump radii r >= eps from Pareto(alpha, eps)."""
    u_base = torch.arange(n_pairs, device=device, dtype=dtype)
    jitter = torch.rand(*shape_prefix, n_pairs, device=device, dtype=dtype)
    u = ((u_base + jitter) / n_pairs).clamp(1e-7, 1.0 - 1e-7)
    alpha_exp = alpha.unsqueeze(-1) if alpha.ndim < u.ndim else alpha
    return eps * (1.0 - u).pow(-1.0 / alpha_exp)


def estimate_nonlocal_naive(
    log_p_fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    log_px: torch.Tensor,
    alpha: torch.Tensor,
    lambda_jump: torch.Tensor,
    eps: float,
    n_samples: int = 128,
) -> torch.Tensor:
    """Naive 1-channel Monte Carlo estimator for I_{nu, >eps}[p](x) / p(x).

    Expects x of shape (B, K, M, 1), log_px of shape (B, K, M, 1),
    and alpha, lambda_jump of shape (B, 1, 1, 1) or broadcastable.
    log_p_fn accepts z of shape (B, K, M, N, 1) and returns (B, K, M, N, 1).
    """
    lambda_eps = compute_outer_jump_rate(alpha, lambda_jump, eps)
    u = torch.rand(*x.shape[:-1], n_samples, device=x.device, dtype=x.dtype).clamp(1e-7, 1.0 - 1e-7)
    signs = torch.where(
        torch.rand_like(u) < 0.5,
        torch.ones_like(u),
        -torch.ones_like(u),
    )
    r = eps * (1.0 - u).pow(-1.0 / alpha)
    y = (signs * r).unsqueeze(-1)
    z = x.unsqueeze(-2) + y
    log_pz = log_p_fn(z)
    log_ratio = (log_pz - log_px.unsqueeze(-2)).clamp_max(45.0)
    g_est = lambda_eps * torch.exp(log_ratio).mean(dim=-2)
    return g_est - lambda_eps


def estimate_nonlocal_antithetic(
    log_p_fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    log_px: torch.Tensor,
    alpha: torch.Tensor,
    lambda_jump: torch.Tensor,
    eps: float,
    n_samples: int = 128,
) -> torch.Tensor:
    """Stratified antithetic Pareto jump estimator (local channel only, omega=0)."""
    lambda_eps = compute_outer_jump_rate(alpha, lambda_jump, eps)
    n_pairs = max(1, n_samples // 2)
    r = _sample_stratified_pareto_radii(x.shape[:-1], n_pairs, alpha, eps, x.device, x.dtype)
    y = torch.cat([r, -r], dim=-1).unsqueeze(-1)
    z = x.unsqueeze(-2) + y
    log_pz = log_p_fn(z)
    log_ratio = (log_pz - log_px.unsqueeze(-2)).clamp_max(45.0)
    g_est = lambda_eps * torch.exp(log_ratio).mean(dim=-2)
    return g_est - lambda_eps


def estimate_nonlocal_dual_defensive_mis(
    log_p_fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    log_px: torch.Tensor,
    alpha: torch.Tensor,
    lambda_jump: torch.Tensor,
    eps: float,
    bulk_z: torch.Tensor,
    log_bulk_proposal_z: torch.Tensor,
    log_p_bulk_z: torch.Tensor,
    n_local: int = 64,
    omega: float = 0.5,
    antithetic: bool = True,
    log_bulk_proposal_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Dual-Defensive Balance-Heuristic MIS estimator for I_{nu, >eps}[p](x) / p(x).

    Channel 1: Local jumps y ~ nu_tilde_eps (stratified antithetic pairs x +/- r_j).
    Channel 2: Shared global bulk samples Z_b ~ p_prop(., t) amortized across all M
               collocation points x at the same (b, k) slice!

    All MIS weight ratios are evaluated strictly in log-space to avoid overflow/underflow.

    Args:
        log_p_fn: Evaluates log p(z, t; Phi) for local shifted points z of shape (B, K, M, N1, 1).
        x: Collocation points of shape (B, K, M, 1).
        log_px: Pre-evaluated log p(x, t; Phi) of shape (B, K, M, 1).
        alpha: Levy stability index of shape (B, 1, 1, 1).
        lambda_jump: Jump intensity of shape (B, 1, 1, 1).
        eps: Singularity split cutoff radius > 0.
        bulk_z: Shared bulk samples of shape (B, K, N2, 1).
        log_bulk_proposal_z: Log density of bulk proposal at bulk_z, shape (B, K, N2, 1).
        log_p_bulk_z: Model log p(bulk_z, t; Phi) pre-evaluated ONCE per (B, K), shape (B, K, N2, 1).
        n_local: Number of local jump evaluations N1.
        omega: Defensive mixture weight in (0, 1).
        antithetic: Whether to use stratified antithetic pairs for local jumps.
        log_bulk_proposal_fn: Optional exact log density of the bulk proposal at z_loc
            (matching log_bulk_proposal_z) to guarantee exact Balance-Heuristic unbiasedness.

    Returns:
        Unbiased estimate of I_{nu, >eps}[p](x) / p(x) with shape (B, K, M, 1).
    """
    lambda_eps = compute_outer_jump_rate(alpha, lambda_jump, eps)
    log_lambda_eps = torch.log(lambda_eps.clamp_min(1e-30))

    # --- Channel 1: Local jumps z_loc = x + y (shape: B, K, M, N1, 1) ---
    if antithetic:
        n_pairs = max(1, n_local // 2)
        r = _sample_stratified_pareto_radii(x.shape[:-1], n_pairs, alpha, eps, x.device, x.dtype)
        y_loc = torch.cat([r, -r], dim=-1).unsqueeze(-1)
    else:
        u = torch.rand(*x.shape[:-1], n_local, device=x.device, dtype=x.dtype).clamp(1e-7, 1.0 - 1e-7)
        signs = torch.where(torch.rand_like(u) < 0.5, torch.ones_like(u), -torch.ones_like(u))
        r = eps * (1.0 - u).pow(-1.0 / alpha)
        y_loc = (signs * r).unsqueeze(-1)

    z_loc = x.unsqueeze(-2) + y_loc
    log_p_loc = log_p_fn(z_loc)
    log_nu_loc = log_normalized_outer_jump_density(y_loc, alpha.unsqueeze(-2), eps)

    # Proposal density q_mix = (1 - omega)*nu_tilde + omega*p_bulk_prop evaluated in log-space.
    if log_bulk_proposal_fn is not None:
        log_prop_loc = log_bulk_proposal_fn(z_loc).detach()
    else:
        log_prop_loc = log_p_loc.detach()
    log_term1_loc = math.log(1.0 - omega) + log_nu_loc
    log_term2_loc = math.log(omega) + log_prop_loc
    log_q_loc = torch.logaddexp(log_term1_loc, log_term2_loc)

    log_w_loc = log_lambda_eps.unsqueeze(-2) + log_p_loc - log_px.unsqueeze(-2) + log_nu_loc - log_q_loc
    # Weight contribution for Channel 1: (1 - omega) * W(z_loc | x, t)
    contrib_loc = (1.0 - omega) * torch.exp(log_w_loc.clamp_max(45.0)).mean(dim=-2)

    # --- Channel 2: Shared Bulk Samples (shape: B, K, 1, N2, 1 broadcast against x: B, K, M, 1, 1) ---
    y_bulk = bulk_z.unsqueeze(2) - x.unsqueeze(-2)  # (B, K, M, N2, 1)
    active_mask = (y_bulk.abs() > eps).to(x.dtype)
    log_nu_bulk = log_normalized_outer_jump_density(y_bulk, alpha.unsqueeze(-2), eps)

    log_p_bulk_exp = log_p_bulk_z.unsqueeze(2)  # (B, K, 1, N2, 1)
    log_prop_bulk_exp = log_bulk_proposal_z.unsqueeze(2)

    log_term1_bulk = math.log(1.0 - omega) + log_nu_bulk
    log_term2_bulk = math.log(omega) + log_prop_bulk_exp
    log_q_bulk = torch.logaddexp(log_term1_bulk, log_term2_bulk)

    log_w_bulk = log_lambda_eps.unsqueeze(-2) + log_p_bulk_exp - log_px.unsqueeze(-2) + log_nu_bulk - log_q_bulk
    contrib_bulk = omega * (active_mask * torch.exp(log_w_bulk.clamp_max(45.0))).mean(dim=-2)

    g_mis = contrib_loc + contrib_bulk
    # Smoothly zero out nonlocal integral when lambda_jump == 0 or alpha == 2.0
    is_active = (lambda_eps > 0.0).to(x.dtype)
    return is_active * (g_mis - lambda_eps)
