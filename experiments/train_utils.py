"""Shared training, collocation sampling, and evaluation helpers for Milestone 1 benchmarks."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.losses import (
    compute_gauge_centered_log_pide_residual,
    compute_ic_loss_gibbs,
    compute_soft_penalty_pide_loss,
)
from src.metrics import compute_all_metrics
from src.models import (
    BoxTruncatedGibbsDeepONet,
    CompactifiedGibbsDeepONet,
    OperatorInputs,
    SoftPenaltyPIDeepONet,
)
from src.utils import composite_gauss_legendre_1d, gauss_legendre_1d


def eval_gmm_1d_torch(
    x: torch.Tensor,
    w1: torch.Tensor,
    m1: torch.Tensor,
    s1: torch.Tensor,
    m2: torch.Tensor,
    s2: torch.Tensor,
) -> torch.Tensor:
    """Evaluate 2-component Gaussian mixture PDF p0(x) in PyTorch."""
    p1 = torch.exp(-0.5 * ((x - m1) / s1) ** 2) / (math.sqrt(2.0 * math.pi) * s1)
    p2 = torch.exp(-0.5 * ((x - m2) / s2) ** 2) / (math.sqrt(2.0 * math.pi) * s2)
    return w1 * p1 + (1.0 - w1) * p2


def sample_batch_phi_and_ic(
    batch_size: int,
    sensor_x: torch.Tensor,
    param_ranges: dict[str, tuple[float, float]],
    ic_x_nodes: torch.Tensor,
    is_ou: bool = False,
    device: torch.device | str = "cpu",
) -> tuple[OperatorInputs, torch.Tensor, torch.Tensor]:
    """Sample a random batch of initial GMM densities p0 and PDE parameters [a, b, D, alpha, lam]."""
    B = batch_size
    dtype = sensor_x.dtype

    # Mix unimodal (50%) and bimodal (50%) Gaussian initial conditions
    is_bimodal = (torch.rand(B, 1, device=device) < 0.5).to(dtype)
    w1 = torch.where(is_bimodal > 0.5, 0.3 + 0.4 * torch.rand(B, 1, device=device, dtype=dtype), torch.ones(B, 1, device=device, dtype=dtype))
    m1 = -0.8 + 1.6 * torch.rand(B, 1, device=device, dtype=dtype)
    s1 = 0.45 + 0.40 * torch.rand(B, 1, device=device, dtype=dtype)
    m2 = -0.8 + 1.6 * torch.rand(B, 1, device=device, dtype=dtype)
    s2 = 0.45 + 0.40 * torch.rand(B, 1, device=device, dtype=dtype)

    p0_sensors = eval_gmm_1d_torch(sensor_x.view(1, -1), w1, m1, s1, m2, s2)
    p0_ic = eval_gmm_1d_torch(ic_x_nodes.view(1, -1), w1, m1, s1, m2, s2).unsqueeze(-1)
    log_p0_ic = torch.log(p0_ic.clamp_min(1e-25))

    def _u(key: str) -> torch.Tensor:
        lo, hi = param_ranges[key]
        return lo + (hi - lo) * torch.rand(B, device=device, dtype=dtype)

    a = _u("a")
    b = torch.zeros(B, device=device, dtype=dtype) if is_ou else _u("b")
    D = _u("D")

    # Ensure 30% pure Gaussian limit samples (alpha=2.0, lam=0.0) for smooth regime crossover
    alpha = _u("alpha")
    lam = _u("lambda_jump")
    pure_gauss_mask = torch.rand(B, device=device) < 0.30
    alpha = torch.where(pure_gauss_mask, torch.full_like(alpha, 2.0), alpha)
    lam = torch.where(pure_gauss_mask, torch.zeros_like(lam), lam)

    params = torch.stack([a, b, D, alpha, lam], dim=-1)
    phi = OperatorInputs(p0_sensors=p0_sensors, params=params)
    return phi, p0_ic, log_p0_ic


def sample_collocation(
    batch_size: int,
    n_t: int,
    n_x: int,
    t_max: float,
    phi: OperatorInputs | None = None,
    core_half_width: float = 4.5,
    tail_half_width: float = 11.0,
    box_only: bool = False,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample space-time collocation points matched to diffusion vs heavy-tail regimes."""
    t_strata = (
        torch.arange(n_t, device=device, dtype=torch.float32).view(1, n_t, 1)
        + torch.rand(batch_size, n_t, 1, device=device)
    ) / float(n_t)
    t_slice = (0.01 + (t_max - 0.01) * (t_strata ** 1.15)).requires_grad_(True)
    if box_only:
        x = (-core_half_width + 2.0 * core_half_width * torch.rand(batch_size, n_t, n_x, 1, device=device)).requires_grad_(True)
        return x, t_slice

    n_core = n_x // 2
    n_tail = n_x - n_core
    x_core = -core_half_width + 2.0 * core_half_width * torch.rand(batch_size, n_t, n_core, 1, device=device)
    signs = torch.where(torch.rand(batch_size, n_t, n_tail, 1, device=device) < 0.5, -1.0, 1.0)
    x_tail_levy = signs * (core_half_width + (tail_half_width - core_half_width) * torch.rand(batch_size, n_t, n_tail, 1, device=device))
    if phi is not None:
        is_levy = ((phi.lambda_jump > 0.0) & (phi.alpha < 2.0)).view(batch_size, 1, 1, 1)
        x_tail_gauss = -core_half_width + 2.0 * core_half_width * torch.rand(batch_size, n_t, n_tail, 1, device=device)
        x_tail = torch.where(is_levy, x_tail_levy, x_tail_gauss)
    else:
        x_tail = x_tail_levy
    x = torch.cat([x_core, x_tail], dim=2).requires_grad_(True)
    return x, t_slice


def train_operator_model(
    model: torch.nn.Module,
    model_name: str,
    param_ranges: dict[str, tuple[float, float]],
    t_max: float,
    is_ou: bool,
    epochs: int = 300,
    batch_size: int = 10,
    n_t: int = 4,
    n_x: int = 28,
    lr: float = 1.5e-3,
    lambda_ic: float = 20.0,
    eps: float = 0.05,
    n_local: int = 12,
    n_bulk: int = 24,
    omega: float = 0.5,
    sensor_half_width: float = 5.0,
    num_sensors: int = 64,
    ic_warmup_steps: int = 250,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Train CompactifiedGibbsDeepONet, BoxTruncatedGibbsDeepONet, or SoftPenaltyPIDeepONet."""
    model = model.to(device)
    sensor_x = torch.linspace(-sensor_half_width, sensor_half_width, num_sensors, device=device)
    ic_half = 3.8 if isinstance(model, BoxTruncatedGibbsDeepONet) else 6.0
    gl_n, gl_w, _, _ = gauss_legendre_1d(96, device=device)
    ic_x_nodes = gl_n * ic_half
    ic_w_nodes = (gl_w * ic_half).view(1, -1, 1)

    is_box = isinstance(model, BoxTruncatedGibbsDeepONet)
    is_soft = isinstance(model, SoftPenaltyPIDeepONet)
    core_hw = 3.95 if is_box else 4.0

    history: list[dict[str, float]] = []
    t_start = time.perf_counter()

    # Stage 1: Fair t=0 Initial Condition warmstart across all operator architectures
    if ic_warmup_steps > 0:
        warm_opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-5)
        warm_sched = torch.optim.lr_scheduler.CosineAnnealingLR(warm_opt, T_max=ic_warmup_steps, eta_min=5e-4)
        for w_step in range(1, ic_warmup_steps + 1):
            model.train()
            warm_opt.zero_grad(set_to_none=True)
            wb = 16
            phi_w, p0_w, lp0_w = sample_batch_phi_and_ic(
                batch_size=wb,
                sensor_x=sensor_x,
                param_ranges=param_ranges,
                ic_x_nodes=ic_x_nodes,
                is_ou=is_ou,
                device=device,
            )
            x_w = ic_x_nodes.view(1, -1, 1).expand(wb, -1, 1)
            if is_soft:
                t0_w = torch.zeros(wb, x_w.shape[1], 1, device=device)
                p0_hat = model(x_w, t0_w, phi_w)
                w_loss = (p0_hat - p0_w).pow(2).mean()
            else:
                w_loss = compute_ic_loss_gibbs(model, x_w, lp0_w, p0_w, phi_w, quad_weights_ic=ic_w_nodes)
            w_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            warm_opt.step()
            warm_sched.step()
            if w_step == ic_warmup_steps:
                print(
                    f"[{model_name}] warmup {w_step:4d}/{ic_warmup_steps} | ic_warm={w_loss.item():.4f} | {time.perf_counter()-t_start:.1f}s",
                    flush=True,
                )

    # Stage 2: Full Physics-Informed PIDE Operator Training
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
    use_duff_ema = not is_soft
    ema_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        phi, p0_ic, log_p0_ic = sample_batch_phi_and_ic(
            batch_size=batch_size,
            sensor_x=sensor_x,
            param_ranges=param_ranges,
            ic_x_nodes=ic_x_nodes,
            is_ou=is_ou,
            device=device,
        )
        x_col, t_col = sample_collocation(
            batch_size=batch_size,
            n_t=n_t,
            n_x=n_x,
            t_max=t_max,
            phi=phi,
            core_half_width=core_hw,
            tail_half_width=11.0,
            box_only=is_box,
            device=device,
        )
        is_gauss_row = ((phi.lambda_jump <= 1e-6) | (phi.alpha >= 1.999)).view(batch_size, 1, 1, 1)
        is_near_gauss_duff = ((phi.lambda_jump <= 1e-4) | (phi.alpha >= 1.95)).view(batch_size, 1, 1, 1)
        if type(model) is CompactifiedGibbsDeepONet:
            with torch.no_grad():
                b_col = model.encode_branch(phi)
                _, cp_col = model.compute_log_z_and_weights(t_col.detach(), phi, b_vec=b_col)
                _, _, _, mu_col, _, _ = model._envelope_params(b_col, t_col.detach(), phi)
                x_bulk_full, _, _ = model.sample_bulk_proposal(cp_col, n_x, mu=mu_col)
                x_bulk_full = x_bulk_full.clamp(-12.0, 12.0)

                if is_ou:
                    # OU Gaussian rows: 75% bulk + 25% stratified flank [1.6, 3.4]
                    n_bulk_g = max(1, int(round(0.75 * n_x)))
                    n_flank_g = max(0, n_x - n_bulk_g)
                    if n_flank_g > 0:
                        f_signs = torch.where(torch.rand(batch_size, n_t, n_flank_g, 1, device=device) < 0.5, -1.0, 1.0)
                        f_strata = (
                            torch.arange(n_flank_g, device=device, dtype=x_bulk_full.dtype).view(1, 1, n_flank_g, 1)
                            + torch.rand(batch_size, n_t, n_flank_g, 1, device=device, dtype=x_bulk_full.dtype)
                        ) / float(n_flank_g)
                        x_gauss_ou = torch.cat([x_bulk_full[:, :, :n_bulk_g, :], f_signs * (1.6 + 1.8 * f_strata)], dim=2)
                    else:
                        x_gauss_ou = x_bulk_full

                    n_bulk_levy = max(1, int(round(0.65 * n_x)))
                    n_tail_levy = n_x - n_bulk_levy
                    if n_tail_levy > 0:
                        signs = torch.where(
                            torch.rand(batch_size, n_t, n_tail_levy, 1, device=device) < 0.5,
                            -1.0,
                            1.0,
                        )
                        x_strata = (
                            torch.arange(n_tail_levy, device=device, dtype=x_bulk_full.dtype).view(1, 1, n_tail_levy, 1)
                            + torch.rand(batch_size, n_t, n_tail_levy, 1, device=device, dtype=x_bulk_full.dtype)
                        ) / float(n_tail_levy)
                        mags = 3.0 + 8.0 * x_strata
                        x_tail_levy = signs * mags
                        x_levy = torch.cat([x_bulk_full[:, :, :n_bulk_levy, :], x_tail_levy], dim=2)
                    else:
                        x_levy = x_bulk_full
                    x_col = torch.where(is_gauss_row, x_gauss_ou, x_levy)
                else:
                    # Duffing Gaussian / near-Gaussian rows: 75% bulk + 25% stratified flank [1.1, 2.6]
                    n_bulk_gd = max(1, int(round(0.75 * n_x)))
                    n_flank_gd = max(0, n_x - n_bulk_gd)
                    if n_flank_gd > 0:
                        gd_signs = torch.where(torch.rand(batch_size, n_t, n_flank_gd, 1, device=device) < 0.5, -1.0, 1.0)
                        gd_strata = (
                            torch.arange(n_flank_gd, device=device, dtype=x_bulk_full.dtype).view(1, 1, n_flank_gd, 1)
                            + torch.rand(batch_size, n_t, n_flank_gd, 1, device=device, dtype=x_bulk_full.dtype)
                        ) / float(n_flank_gd)
                        x_gauss_duff = torch.cat(
                            [x_bulk_full[:, :, :n_bulk_gd, :].clamp(-2.4, 2.4), gd_signs * (1.0 + 1.4 * gd_strata)],
                            dim=2,
                        )
                    else:
                        x_gauss_duff = x_bulk_full.clamp(-2.4, 2.4)

                    # Duffing Levy rows: 55% bulk + 25% shoulder [1.5, 4.5] + 20% outer CKM tail [4.5, 10.5]
                    n_bulk_l = max(1, int(round(0.55 * n_x)))
                    n_sh_l = max(1, int(round(0.25 * n_x)))
                    n_tail_l = max(0, n_x - n_bulk_l - n_sh_l)
                    sh_signs = torch.where(torch.rand(batch_size, n_t, n_sh_l, 1, device=device) < 0.5, -1.0, 1.0)
                    sh_strata = (
                        torch.arange(n_sh_l, device=device, dtype=x_bulk_full.dtype).view(1, 1, n_sh_l, 1)
                        + torch.rand(batch_size, n_t, n_sh_l, 1, device=device, dtype=x_bulk_full.dtype)
                    ) / float(n_sh_l)
                    x_sh_l = sh_signs * (1.5 + 3.0 * sh_strata)
                    parts_l = [x_bulk_full[:, :, :n_bulk_l, :].clamp(-10.5, 10.5), x_sh_l]
                    if n_tail_l > 0:
                        signs = torch.where(
                            torch.rand(batch_size, n_t, n_tail_l, 1, device=device) < 0.5,
                            -1.0,
                            1.0,
                        )
                        l_strata = (
                            torch.arange(n_tail_l, device=device, dtype=x_bulk_full.dtype).view(1, 1, n_tail_l, 1)
                            + torch.rand(batch_size, n_t, n_tail_l, 1, device=device, dtype=x_bulk_full.dtype)
                        ) / float(n_tail_l)
                        parts_l.append(signs * (4.5 + 6.0 * l_strata))
                    x_levy_duff = torch.cat(parts_l, dim=2)
                    x_col = torch.where(is_near_gauss_duff, x_gauss_duff, x_levy_duff)
            x_col = x_col.detach().requires_grad_(True)

        if is_soft:
            loss, loss_dict = compute_soft_penalty_pide_loss(
                model=model,
                x=x_col,
                t_slice=t_col,
                phi=phi,
                x_ic=ic_x_nodes.view(1, -1, 1).expand(batch_size, -1, 1),
                p0_ic=p0_ic,
                eps=eps,
                n_local=n_local,
                mass_domain=12.0,
                lambda_ic=lambda_ic,
                lambda_pos=15.0,
                lambda_mass=15.0,
            )
            pde_val = float(loss_dict["loss_pde"].item())
            ic_val = float(loss_dict["loss_ic"].item())
        else:
            res, _ = compute_gauge_centered_log_pide_residual(
                model=model,
                x=x_col,
                t_slice=t_col,
                phi=phi,
                eps=eps,
                n_local=n_local,
                n_bulk=n_bulk,
                omega=omega,
                antithetic=True,
                gauge_centering=True,
            )
            x_det_w = x_col.detach()
            if type(model) is CompactifiedGibbsDeepONet:
                if is_ou:
                    scale_w_gauss = 1.0 / (1.0 + 0.05 * (x_det_w ** 2))
                    scale_w_levy = torch.ones_like(x_det_w)
                    scale_w = torch.where(is_gauss_row, scale_w_gauss, scale_w_levy)
                else:
                    scale_w_gauss = 1.0 / (1.0 + 0.08 * (x_det_w ** 2) + 0.008 * (x_det_w ** 4))
                    scale_w_levy = 1.0 / (1.0 + 0.15 * (x_det_w ** 2))
                    scale_w = torch.where(is_near_gauss_duff, scale_w_gauss, scale_w_levy)
            else:
                if is_ou:
                    scale_w = 1.0 / (1.0 + 0.12 * (x_det_w ** 2))
                else:
                    scale_w = 1.0 / (1.0 + 0.12 * (x_det_w ** 2) + 0.02 * (x_det_w ** 4))
            delta_val = 3.0 if (not is_ou) else 4.0
            loss_pde = F.huber_loss(res * scale_w, torch.zeros_like(res), delta=delta_val)
            loss_ic = compute_ic_loss_gibbs(
                model=model,
                x_ic=ic_x_nodes.view(1, -1, 1).expand(batch_size, -1, 1),
                log_p0_ic=log_p0_ic,
                p0_ic=p0_ic,
                phi=phi,
                quad_weights_ic=ic_w_nodes,
            )
            loss = loss_pde + lambda_ic * loss_ic
            pde_val = float(loss_pde.item())
            ic_val = float(loss_ic.item())

        if (not is_soft) and (not math.isfinite(loss.item()) or pde_val > 5000.0):
            optimizer.zero_grad(set_to_none=True)
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0 if (not is_soft) else 5.0)
        optimizer.step()
        scheduler.step()

        if use_duff_ema and epoch >= max(1, epochs // 3):
            with torch.no_grad():
                cur_sd = model.state_dict()
                if ema_state is None:
                    ema_state = {k: v.detach().clone() for k, v in cur_sd.items()}
                else:
                    for k, v in cur_sd.items():
                        if v.is_floating_point():
                            ema_state[k].mul_(0.985).add_(v.detach(), alpha=0.015)
                        else:
                            ema_state[k].copy_(v.detach())

        if epoch == 10 or epoch % max(1, epochs // 8) == 0 or epoch == epochs:
            elapsed = time.perf_counter() - t_start
            history.append(
                {
                    "epoch": float(epoch),
                    "loss": float(loss.item()),
                    "loss_pde": pde_val,
                    "loss_ic": ic_val,
                    "elapsed_s": elapsed,
                }
            )
            print(
                f"[{model_name}] epoch {epoch:4d}/{epochs} | total={loss.item():.4f} "
                f"pde={pde_val:.4f} ic={ic_val:.4f} | {elapsed:.1f}s",
                flush=True,
            )

    if use_duff_ema and ema_state is not None:
        model.load_state_dict(ema_state)

    total_time = time.perf_counter() - t_start
    return {"history": history, "train_time_s": total_time}


@torch.no_grad()
def predict_on_grid(
    model: torch.nn.Module,
    phi: OperatorInputs,
    x_grid: np.ndarray,
    t_val: float,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, float]:
    """Evaluate predicted PDF on x_grid at t_val and integrate true whole-space mass."""
    model.eval()
    x_t = torch.tensor(x_grid, dtype=torch.float32, device=device).view(1, 1, -1, 1)
    t_t = torch.tensor([[[t_val]]], dtype=torch.float32, device=device)

    p_out = model.prob(x_t, t_t, phi).squeeze().cpu().numpy()

    if isinstance(model, SoftPenaltyPIDeepONet):
        # Soft-penalty lacks analytical R-normalization; integrate wide composite GL on [-250, 250]
        panels = [(-250.0, -40.0), (-40.0, -12.0), (-12.0, -4.0), (-4.0, 4.0), (4.0, 12.0), (12.0, 40.0), (40.0, 250.0)]
        gl_n, gl_w = np.polynomial.legendre.leggauss(64)
        xs_list, ws_list = [], []
        for a_p, b_p in panels:
            mid, half = 0.5 * (a_p + b_p), 0.5 * (b_p - a_p)
            xs_list.append(mid + half * gl_n)
            ws_list.append(half * gl_w)
        x_wide = np.concatenate(xs_list)
        w_wide = np.concatenate(ws_list)
        x_wt = torch.tensor(x_wide, dtype=torch.float32, device=device).view(1, 1, -1, 1)
        p_wide = model.prob(x_wt, t_t, phi).squeeze().cpu().numpy()
        mass_whole = float(np.sum(p_wide * w_wide))
    elif isinstance(model, BoxTruncatedGibbsDeepONet):
        L = float(model.box_half_width)
        gl_n, gl_w = np.polynomial.legendre.leggauss(128)
        x_box = (gl_n * L).astype(np.float64)
        w_box = (gl_w * L).astype(np.float64)
        x_bt = torch.tensor(x_box, dtype=torch.float32, device=device).view(1, 1, -1, 1)
        p_box = model.prob(x_bt, t_t, phi).squeeze().cpu().numpy()
        mass_whole = float(np.sum(p_box * w_box))
    else:
        # Independent 896-node stereographic pullback over all R (ell_eval=3.5 != model ell=2.0) in float64
        ell_eval = 3.5
        edges_eval = (-1.0, -0.9998, -0.998, -0.99, -0.95, -0.80, -0.50, 0.0, 0.50, 0.80, 0.95, 0.99, 0.998, 0.9998, 1.0)
        u_eval, wu_eval, _, _ = composite_gauss_legendre_1d(
            n_per_panel=64, panel_edges=edges_eval, device="cpu", dtype=torch.float64
        )
        u_np = u_eval.numpy()
        wu_np = wu_eval.numpy()
        s_np = u_np * u_np
        oms_np = 1.0 - s_np
        x_wide = ell_eval * u_np / oms_np
        jac_np = ell_eval * (1.0 + s_np) / (oms_np * oms_np)
        w_wide = wu_np * jac_np
        import copy
        mdl64 = copy.deepcopy(model).cpu().to(torch.float64)
        mdl64.eval()
        phi64 = type(phi)(p0_sensors=phi.p0_sensors.detach().cpu().to(torch.float64), params=phi.params.detach().cpu().to(torch.float64))
        x_wt = torch.tensor(x_wide, dtype=torch.float64).view(1, 1, -1, 1)
        t_t64 = torch.tensor([[[t_val]]], dtype=torch.float64)
        with torch.no_grad():
            p_wide = mdl64.prob(x_wt, t_t64, phi64).squeeze().numpy()
        mass_whole = float(np.sum(p_wide * w_wide))
    return p_out, mass_whole


def aggregate_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    """Compute mean of numeric metrics across test cases (ignoring NaNs cleanly)."""
    keys = [
        "mass_violation",
        "negativity_rate",
        "kl_div",
        "tv_dist",
        "wasserstein_1",
        "global_rel_l2",
        "tail_rel_l2",
        "tail_exp_err",
    ]
    out: dict[str, float] = {}
    for k in keys:
        vals = [r[k] for r in rows if not math.isnan(r[k])]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


def compute_rank_thresholds(
    rows: list[dict[str, Any]],
    metric_specs: list[tuple[str, Any]],
) -> dict[str, tuple[str | None, str | None]]:
    """Compute (1st_formatted_str, unique_2nd_formatted_str) per column for lower-is-better tables."""
    ranks: dict[str, tuple[str | None, str | None]] = {}
    for key, fmt_fn in metric_specs:
        valid = sorted(
            (float(r[key]), fmt_fn(float(r[key])))
            for r in rows
            if key in r and not math.isnan(float(r[key]))
        )
        if not valid:
            ranks[key] = (None, None)
            continue
        best_str = valid[0][1]
        best_count = sum(1 for _, s in valid if s == best_str)
        second_str: str | None = None
        if best_count == 1:
            for _, s in valid:
                if s != best_str:
                    second_str = s
                    break
        ranks[key] = (best_str, second_str)
    return ranks


def format_ranked_cell(
    val: float,
    key: str,
    fmt_fn: Any,
    ranks: dict[str, tuple[str | None, str | None]],
) -> str:
    """Format a table cell with bold 1st place and underlined unique 2nd place."""
    if math.isnan(val):
        return "--"
    s = fmt_fn(val)
    best_s, second_s = ranks.get(key, (None, None))
    if best_s is not None and s == best_s:
        return rf"\textbf{{{s}}}"
    if second_s is not None and s == second_s:
        return rf"\underline{{{s}}}"
    return s
