"""Gauge-invariant relative Log-PIDE residuals, IC losses, and baseline soft-penalty losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.levy_quadrature import (
    _sample_stratified_pareto_radii,
    compute_effective_diffusion,
    compute_outer_jump_rate,
    estimate_nonlocal_antithetic,
    estimate_nonlocal_dual_defensive_mis,
    estimate_nonlocal_naive,
)
from src.models import BoxTruncatedGibbsDeepONet, CompactifiedGibbsDeepONet, OperatorInputs, SoftPenaltyPIDeepONet
from src.utils import gauss_legendre_1d


def compute_gauge_centered_log_pide_residual(
    model: CompactifiedGibbsDeepONet | BoxTruncatedGibbsDeepONet,
    x: torch.Tensor,
    t_slice: torch.Tensor,
    phi: OperatorInputs,
    eps: float = 0.05,
    n_local: int = 64,
    n_bulk: int = 64,
    omega: float = 0.5,
    antithetic: bool = True,
    gauge_centering: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the Gauge-invariant relative Log-PIDE residual R_log(x, t; Phi).

    Args:
        model: CompactifiedGibbsDeepONet or BoxTruncatedGibbsDeepONet.
        x: Collocation coordinates (B, K, M, 1).
        t_slice: Collocation time points (B, K, 1).
        phi: OperatorInputs batch of size B.
    Returns:
        residual: (B, K, M, 1) PDE residual in log-space.
        aux: Dict with 'log_z', 'cell_probs', 'dt_log_p', 'log_px'.
    """
    x_req = x if x.requires_grad else x.detach().requires_grad_(True)
    t_req = t_slice if t_slice.requires_grad else t_slice.detach().requires_grad_(True)

    b_vec = model.encode_branch(phi)
    log_z, cell_probs = model.compute_log_z_and_weights(t_req, phi, b_vec=b_vec)

    t_exp = t_req.unsqueeze(2).expand_as(x_req)
    s_raw = model.raw_log_density(x_req, t_exp, phi, b_vec=b_vec)
    log_px = s_raw - log_z.unsqueeze(2)

    ds_dt = torch.autograd.grad(s_raw.sum(), t_exp, create_graph=True)[0]
    if gauge_centering and log_z.requires_grad:
        d_log_z_dt = torch.autograd.grad(log_z.sum(), t_req, create_graph=True)[0]
        dt_ell = ds_dt - d_log_z_dt.unsqueeze(2)
    else:
        dt_ell = ds_dt

    d_ell_dx = torch.autograd.grad(s_raw.sum(), x_req, create_graph=True)[0]
    d2_ell_dx2 = torch.autograd.grad(d_ell_dx.sum(), x_req, create_graph=True)[0]

    a = phi.a.view(-1, 1, 1, 1)
    b = phi.b.view(-1, 1, 1, 1)
    D = phi.D.view(-1, 1, 1, 1)
    alpha = phi.alpha.view(-1, 1, 1, 1)
    lam = phi.lambda_jump.view(-1, 1, 1, 1)

    drift = a * x_req - b * (x_req * x_req * x_req)
    d_drift_dx = a - 3.0 * b * (x_req * x_req)
    D_eff = compute_effective_diffusion(D, alpha, lam, eps=eps)

    local_res = (
        dt_ell
        + d_drift_dx
        + drift * d_ell_dx
        - 0.5 * D_eff * (d2_ell_dx2 + d_ell_dx * d_ell_dx)
    )

    has_jumps = bool(((lam > 0.0) & (alpha < 2.0)).any().item())
    if has_jumps:
        # Detach coordinate leaves (x, t) for nonlocal evaluation so autograd tracks parameter
        # weights without building unused second-order spatial/temporal graphs across N1 shifts.
        t_det = t_req.detach()
        x_det = x_req.detach()
        log_z_det, cell_probs_det = model.compute_log_z_and_weights(t_det, phi, b_vec=b_vec)
        log_px_for_nl = model.raw_log_density(x_det, t_det.unsqueeze(2).expand_as(x_det), phi, b_vec=b_vec) - log_z_det.unsqueeze(2)
        mu_nl: torch.Tensor | float = 0.0
        if type(model) is CompactifiedGibbsDeepONet:
            _, _, _, mu_nl, _, _ = model._envelope_params(b_vec, t_det, phi)
        def log_p_loc_fn(z_loc: torch.Tensor) -> torch.Tensor:
            return model.log_prob(z_loc, t_det, phi, b_vec=b_vec, log_z=log_z_det)

        if omega <= 0.0:
            if antithetic:
                nonlocal_ratio = estimate_nonlocal_antithetic(
                    log_p_fn=log_p_loc_fn,
                    x=x_det,
                    log_px=log_px_for_nl,
                    alpha=alpha,
                    lambda_jump=lam,
                    eps=eps,
                    n_samples=n_local,
                )
            else:
                nonlocal_ratio = estimate_nonlocal_naive(
                    log_p_fn=log_p_loc_fn,
                    x=x_det,
                    log_px=log_px_for_nl,
                    alpha=alpha,
                    lambda_jump=lam,
                    eps=eps,
                    n_samples=n_local,
                )
        else:
            bulk_z, log_bulk_prop_z, eval_bulk_log_pdf_fn = model.sample_bulk_proposal(cell_probs_det, n_bulk, mu=mu_nl)
            log_p_bulk_z = model.log_prob(bulk_z, t_det, phi, b_vec=b_vec, log_z=log_z_det)
            nonlocal_ratio = estimate_nonlocal_dual_defensive_mis(
                log_p_fn=log_p_loc_fn,
                x=x_det,
                log_px=log_px_for_nl,
                alpha=alpha,
                lambda_jump=lam,
                eps=eps,
                bulk_z=bulk_z,
                log_bulk_proposal_z=log_bulk_prop_z,
                log_p_bulk_z=log_p_bulk_z,
                n_local=n_local,
                omega=omega,
                antithetic=antithetic,
                log_bulk_proposal_fn=eval_bulk_log_pdf_fn,
            )
        res = local_res - nonlocal_ratio
    else:
        res = local_res

    aux = {
        "log_z": log_z,
        "cell_probs": cell_probs,
        "dt_log_p": dt_ell,
        "log_px": log_px,
    }
    return res, aux


def compute_ic_loss_gibbs(
    model: CompactifiedGibbsDeepONet | BoxTruncatedGibbsDeepONet,
    x_ic: torch.Tensor,
    log_p0_ic: torch.Tensor,
    p0_ic: torch.Tensor,
    phi: OperatorInputs,
    quad_weights_ic: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute initial condition loss at t=0 combining weighted log-MSE and KL divergence."""
    B = x_ic.shape[0]
    t0 = torch.zeros(B, 1, 1, device=x_ic.device, dtype=x_ic.dtype)
    log_p_hat0 = model.log_prob(x_ic.unsqueeze(1), t0, phi).squeeze(1)  # (B, M_ic, 1)
    log_diff_sq = (log_p_hat0 - log_p0_ic).pow(2)
    if quad_weights_ic is not None:
        # Weight by true initial density p0 * dx (approximate KL + weighted log-MSE)
        w = (p0_ic * quad_weights_ic).detach()
        w_norm = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
        kl = (w * (log_p0_ic - log_p_hat0)).sum(dim=1).mean()
        w_log_mse = (w_norm * log_diff_sq).sum(dim=1).mean()
        tail_band_mse = ((p0_ic > 1e-5).to(log_diff_sq.dtype) * log_diff_sq).mean()
        return w_log_mse + kl.clamp_min(0.0) + 0.25 * tail_band_mse
    return log_diff_sq.mean()


def compute_soft_penalty_pide_loss(
    model: SoftPenaltyPIDeepONet,
    x: torch.Tensor,
    t_slice: torch.Tensor,
    phi: OperatorInputs,
    x_ic: torch.Tensor,
    p0_ic: torch.Tensor,
    eps: float = 0.05,
    n_local: int = 64,
    mass_domain: float = 6.0,
    lambda_ic: float = 20.0,
    lambda_pos: float = 10.0,
    lambda_mass: float = 10.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Standard Soft-Penalty PI-DeepONet loss on raw density p_hat(x, t)."""
    x_req = x if x.requires_grad else x.detach().requires_grad_(True)
    t_req = t_slice if t_slice.requires_grad else t_slice.detach().requires_grad_(True)

    b_vec = model.encode_branch(phi)
    t_exp = t_req.unsqueeze(2).expand_as(x_req)
    p_x = model(x_req, t_exp, phi, b_vec=b_vec)

    dp_dt = torch.autograd.grad(p_x.sum(), t_exp, create_graph=True)[0]
    dp_dx = torch.autograd.grad(p_x.sum(), x_req, create_graph=True)[0]
    d2p_dx2 = torch.autograd.grad(dp_dx.sum(), x_req, create_graph=True)[0]

    a = phi.a.view(-1, 1, 1, 1)
    b = phi.b.view(-1, 1, 1, 1)
    D = phi.D.view(-1, 1, 1, 1)
    alpha = phi.alpha.view(-1, 1, 1, 1)
    lam = phi.lambda_jump.view(-1, 1, 1, 1)

    drift = a * x_req - b * (x_req * x_req * x_req)
    d_drift_dx = a - 3.0 * b * (x_req * x_req)
    D_eff = compute_effective_diffusion(D, alpha, lam, eps=eps)

    local_res = dp_dt + d_drift_dx * p_x + drift * dp_dx - 0.5 * D_eff * d2p_dx2

    has_jumps = bool(((lam > 0.0) & (alpha < 2.0)).any().item())
    if has_jumps:
        lambda_eps = compute_outer_jump_rate(alpha, lam, eps)
        n_pairs = max(1, n_local // 2)
        r = _sample_stratified_pareto_radii(x_req.shape[:-1], n_pairs, alpha.squeeze(-1), eps, x_req.device, x_req.dtype)
        y = torch.cat([r, -r], dim=-1).unsqueeze(-1)
        z = x_req.unsqueeze(-2) + y
        t_z = t_exp.unsqueeze(-2).expand_as(z)
        p_z = model(z, t_z, phi, b_vec=b_vec)
        nonlocal_int = lambda_eps * (p_z - p_x.unsqueeze(-2)).mean(dim=-2)
        res = local_res - nonlocal_int
    else:
        res = local_res

    loss_pde = res.pow(2).mean()

    # IC loss
    B = x_ic.shape[0]
    t0 = torch.zeros(B, x_ic.shape[1], 1, device=x_ic.device, dtype=x_ic.dtype)
    p_hat0 = model(x_ic, t0, phi, b_vec=b_vec)
    loss_ic = (p_hat0 - p0_ic).pow(2).mean()

    # Soft positivity penalty
    loss_pos = F.relu(-p_x).pow(2).mean()

    # Soft mass penalty on [-mass_domain, mass_domain]
    nodes, weights, _, _ = gauss_legendre_1d(128, device=x.device, dtype=x.dtype)
    x_m = (nodes * mass_domain).view(1, 1, 128, 1).expand(B, t_req.shape[1], 128, 1)
    t_m = t_req.unsqueeze(2).expand_as(x_m)
    p_m = model(x_m, t_m, phi, b_vec=b_vec)
    w_m = (weights * mass_domain).view(1, 1, 128, 1)
    mass_pred = (p_m * w_m).sum(dim=2)
    loss_mass = (mass_pred - 1.0).pow(2).mean()

    total = loss_pde + lambda_ic * loss_ic + lambda_pos * loss_pos + lambda_mass * loss_mass
    return total, {
        "loss_pde": loss_pde,
        "loss_ic": loss_ic,
        "loss_pos": loss_pos,
        "loss_mass": loss_mass,
    }
