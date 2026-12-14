"""Smooth stereographic compactification u: R^d <-> B_1(0) and tail-matched envelopes."""

from __future__ import annotations

import math

import torch


def forward_u(
    x: torch.Tensor,
    mu: torch.Tensor | float = 0.0,
    ell: float = 2.0,
) -> torch.Tensor:
    """Map x in R^d smoothly and bijectively onto the open unit ball B_1(0).

    Uses u(x) = 2 * ((x - mu)/ell) / (1 + sqrt(1 + 4 * ||(x - mu)/ell||^2)),
    which avoids torch.norm and therefore has C^infinity derivatives at x == mu.
    """
    dx = (x - mu) / ell
    r_sq = (dx * dx).sum(dim=-1, keepdim=True)
    denom = 1.0 + torch.sqrt(1.0 + 4.0 * r_sq)
    return 2.0 * dx / denom


def inverse_x(
    u: torch.Tensor,
    mu: torch.Tensor | float = 0.0,
    ell: float = 2.0,
) -> torch.Tensor:
    """Inverse stereographic map x(u) = mu + ell * u / (1 - ||u||^2) from B_1(0) to R^d."""
    u_sq = (u * u).sum(dim=-1, keepdim=True)
    one_minus_u_sq = (1.0 - u_sq).clamp_min(1e-12)
    return mu + ell * u / one_minus_u_sq


def log_abs_det_jacobian_x_wrt_u(u: torch.Tensor, ell: float = 2.0) -> torch.Tensor:
    """Compute log |det(dx / du)| = d*log(ell) + log(1 + ||u||^2) - (d + 1)*log(1 - ||u||^2)."""
    dim = u.shape[-1]
    u_sq = (u * u).sum(dim=-1, keepdim=True)
    one_minus_u_sq = (1.0 - u_sq).clamp_min(1e-12)
    return dim * math.log(ell) + torch.log1p(u_sq) - (dim + 1.0) * torch.log(one_minus_u_sq)


def log_abs_det_jacobian_u_wrt_x(
    x: torch.Tensor,
    mu: torch.Tensor | float = 0.0,
    ell: float = 2.0,
) -> torch.Tensor:
    """Compute log |det(du / dx)| = -log |det(dx / du)| cleanly via forward_u."""
    u = forward_u(x, mu=mu, ell=ell)
    return -log_abs_det_jacobian_x_wrt_u(u, ell=ell)


def psi_confining(r_sq: torch.Tensor, drift_degree_gamma: int = 3) -> torch.Tensor:
    """Dimensionless confining potential core matching polynomial drift degree gamma."""
    if drift_degree_gamma == 1:
        return r_sq
    if drift_degree_gamma == 3:
        return r_sq + 0.25 * (r_sq * r_sq)
    power = 0.5 * (drift_degree_gamma + 1)
    return r_sq + 0.25 * r_sq.clamp_min(0.0).pow(power)


def _cap_confining_energy(bp: torch.Tensor) -> torch.Tensor:
    """Exact identity up to 450 nats (p >= 1e-195); prevents float64 exp underflow at extreme |x|."""
    return torch.where(
        bp <= 450.0,
        bp,
        450.0 + 42.0 * torch.log1p((bp - 450.0).clamp_min(0.0) / 42.0),
    )


def _stable_logaddexp_gated(
    log_light: torch.Tensor,
    log_heavy_unweighted: torch.Tensor,
    pi_tail: torch.Tensor,
) -> torch.Tensor:
    """Compute log(exp(log_light) + pi_tail * exp(log_heavy_unweighted)) safely to 2nd order in float32.

    Avoids PyTorch C++ LogaddexpBackward0 exp(b - a) -> inf -> NaN when |b - a| > 88.7 in float32.
    """
    has_tail = pi_tail > 0.0
    safe_pi = torch.where(has_tail, pi_tail.clamp_min(1e-30), torch.ones_like(pi_tail))
    b_val = torch.log(safe_pi) + log_heavy_unweighted
    b_eff = torch.where(has_tail, b_val, log_light - 80.0)
    m = torch.maximum(log_light, b_eff).detach()
    exp_a = torch.exp((log_light - m).clamp_min(-80.0))
    exp_b = torch.where(has_tail, torch.exp((b_eff - m).clamp_min(-80.0)), torch.zeros_like(exp_a))
    return m + torch.log((exp_a + exp_b).clamp_min(1e-38))


def log_tail_envelope(
    x: torch.Tensor,
    kappa: torch.Tensor,
    beta_conf: torch.Tensor,
    pi_tail: torch.Tensor,
    mu: torch.Tensor | float = 0.0,
    ell: float = 2.0,
    drift_degree_gamma: int = 3,
    c2_quad: torch.Tensor | None = None,
    c1_lin: torch.Tensor | None = None,
    tail_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Evaluate the continuous two-regime tail envelope log E(x, t; Phi).

    Combines a confining sub-Gaussian/quartic core (-beta_conf * psi(r^2)) with the
    Chechkin-Klafter-Metzler algebraic tail matching both the exact power-law slope and
    the physical tail knee scale ell_tail (quadratic (1+r_t^2)^{-(d+kappa)/2} for gamma=1,
    quartic (1+r_t^4)^{-(d+kappa)/4} for gamma>=3). When pi_tail == 0, returns log_light
    exactly without epsilon leakage or second-order autograd NaNs.
    """
    dim = x.shape[-1]
    dx = (x - mu) / ell
    r_sq = (dx * dx).sum(dim=-1, keepdim=True)
    if c2_quad is not None:
        lin_term = (c1_lin * dx).sum(dim=-1, keepdim=True) if c1_lin is not None else 0.0
        bp = -lin_term - c2_quad * r_sq + 0.25 * beta_conf * (r_sq * r_sq)
    else:
        bp = beta_conf * psi_confining(r_sq, drift_degree_gamma=drift_degree_gamma)
    log_light = -_cap_confining_energy(bp)

    if tail_scale is None:
        r_tail_sq = r_sq
    elif isinstance(tail_scale, (int, float)):
        dx_t = (x - mu) / max(float(tail_scale), 1e-4)
        r_tail_sq = (dx_t * dx_t).sum(dim=-1, keepdim=True)
    else:
        dx_t = (x - mu) / tail_scale.clamp_min(1e-4)
        r_tail_sq = (dx_t * dx_t).sum(dim=-1, keepdim=True)

    if drift_degree_gamma >= 3:
        log_heavy_unweighted = -0.25 * (dim + kappa) * torch.log1p((r_tail_sq * r_tail_sq).clamp_max(1e24))
    else:
        log_heavy_unweighted = -0.5 * (dim + kappa) * torch.log1p(r_tail_sq)
    return _stable_logaddexp_gated(log_light, log_heavy_unweighted, pi_tail)


def log_pullback_envelope_and_jacobian(
    u: torch.Tensor,
    kappa: torch.Tensor,
    beta_conf: torch.Tensor,
    pi_tail: torch.Tensor,
    ell: float = 2.0,
    drift_degree_gamma: int = 3,
    c2_quad: torch.Tensor | None = None,
    c1_lin: torch.Tensor | None = None,
    tail_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Evaluate log(E(x(u)) * |det dx/du|) on u in B_1(0) with exact algebraic cancellation.

    The singular factor (1 - ||u||^2)^{-(d+1)} from the stereographic Jacobian cancels
    with (1 + r_tail^2)^{-(d+kappa)/2} (or (1 + r_tail^4)^{-(d+kappa)/4}) to yield
    (kappa - 1)*log(1 - ||u||^2), producing a smooth, bounded integrand on [-1, 1]^d
    for all kappa >= 1.
    """
    dim = u.shape[-1]
    s = (u * u).sum(dim=-1, keepdim=True)
    one_minus_s = (1.0 - s).clamp_min(1e-12)
    r_sq_safe = (s / (one_minus_s * one_minus_s)).clamp_max(1e6)

    log_jac = dim * math.log(ell) + torch.log1p(s) - (dim + 1.0) * torch.log(one_minus_s)
    if c2_quad is not None:
        r_signed = (u / one_minus_s).clamp(-1e3, 1e3)
        lin_term = (c1_lin * r_signed).sum(dim=-1, keepdim=True) if c1_lin is not None else 0.0
        bp = -lin_term - c2_quad * r_sq_safe + 0.25 * beta_conf * (r_sq_safe * r_sq_safe)
    else:
        psi = psi_confining(r_sq_safe, drift_degree_gamma=drift_degree_gamma)
        bp = beta_conf * psi
    log_light_plus_jac = -_cap_confining_energy(bp) + log_jac

    if tail_scale is None:
        scale_ratio: torch.Tensor | float = 1.0
    elif isinstance(tail_scale, (int, float)):
        scale_ratio = ell / max(float(tail_scale), 1e-4)
    else:
        scale_ratio = ell / tail_scale.clamp_min(1e-4)

    if drift_degree_gamma >= 3:
        sr4 = scale_ratio ** 4
        denom_q = ((one_minus_s ** 4) + sr4 * (s * s)).clamp_min(1e-24)
        log_heavy_unweighted_plus_jac = (
            dim * math.log(ell)
            + torch.log1p(s)
            + (kappa - 1.0) * torch.log(one_minus_s)
            - 0.25 * (dim + kappa) * torch.log(denom_q)
        )
    else:
        sr2 = scale_ratio * scale_ratio
        denom_2 = ((one_minus_s * one_minus_s) + sr2 * s).clamp_min(1e-24)
        log_heavy_unweighted_plus_jac = (
            dim * math.log(ell)
            + torch.log1p(s)
            + (kappa - 1.0) * torch.log(one_minus_s)
            - 0.5 * (dim + kappa) * torch.log(denom_2)
        )
    return _stable_logaddexp_gated(log_light_plus_jac, log_heavy_unweighted_plus_jac, pi_tail)
