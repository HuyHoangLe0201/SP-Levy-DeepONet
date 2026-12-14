"""Milestone 3B: Four Systematic Ablation Studies across Loss, Quadrature/eps, Tail Bias, and Dimensional Scaling."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path("C:/Users/Le Huy Hoang/.gemini/config/skills/scientific-figures-tables/scripts")))

import pub_style  # noqa: E402
from experiments import fig_utils  # noqa: E402
from experiments.run_benchmark0_ou import TEST_CASES as OU_CASES, make_test_phi as make_ou_phi  # noqa: E402
from experiments.run_benchmark1_duffing import TEST_CASES as DUFFING_CASES, make_test_phi as make_duffing_phi  # noqa: E402
from experiments.run_benchmark3_highdim_and_inverse import _evaluate_nd_model, _sample_nd_batch, _sample_nd_collocation  # noqa: E402
from experiments.train_utils import aggregate_metrics, compute_rank_thresholds, format_ranked_cell, predict_on_grid, sample_batch_phi_and_ic, sample_collocation  # noqa: E402
from src.coupling_flow import AlphaConditionedCouplingFlow, compute_nd_log_pide_loss  # noqa: E402
from src.losses import compute_gauge_centered_log_pide_residual, compute_ic_loss_gibbs  # noqa: E402
from src.metrics import compute_all_metrics  # noqa: E402
from src.models import BoxTruncatedGibbsDeepONet, CompactifiedGibbsDeepONet  # noqa: E402
from src.reference_solvers import analytical_ou_pdf, solve_1d_levy_pide_crank_nicolson  # noqa: E402
from src.utils import gauss_legendre_1d, resolve_device, set_seed  # noqa: E402


OU_PARAM_RANGES = {
    "a": (-1.5, -0.5),
    "b": (0.0, 0.0),
    "D": (0.10, 0.40),
    "alpha": (1.30, 2.00),
    "lambda_jump": (0.00, 0.40),
}

DUFFING_PARAM_RANGES = {
    "a": (-1.0, 1.0),
    "b": (0.5, 2.0),
    "D": (0.10, 0.50),
    "alpha": (1.30, 2.00),
    "lambda_jump": (0.00, 0.50),
}


def _train_1d_ou_variant(
    model: torch.nn.Module,
    label: str,
    epochs: int = 240,
    ic_warmup: int = 200,
    batch_size: int = 10,
    n_t: int = 4,
    n_x: int = 28,
    n_local: int = 16,
    n_bulk: int = 32,
    eps: float = 0.05,
    omega: float = 0.5,
    antithetic: bool = True,
    gauge_centering: bool = True,
    loss_mode: str = "log_huber",
    disable_tail_envelope: bool = False,
    device: torch.device = torch.device("cpu"),
) -> tuple[float, dict]:
    """Train a 1D OU operator variant with controlled settings and evaluate on OU_CASES."""
    model = model.to(device)
    t_max = 1.5
    num_sensors, sensor_hw = 64, 5.0
    sensor_x = torch.linspace(-sensor_hw, sensor_hw, num_sensors, device=device)
    is_box = isinstance(model, BoxTruncatedGibbsDeepONet)
    ic_half = 3.8 if is_box else 6.0
    gl_n, gl_w, _, _ = gauss_legendre_1d(96, device=device)
    ic_x_nodes = gl_n * ic_half
    ic_w_nodes = (gl_w * ic_half).view(1, -1, 1)

    # Optionally suppress CKM tail weight identically for Ablation 3 pure-Gaussian-envelope variant
    if disable_tail_envelope and hasattr(model, "tail_head"):
        for p in model.tail_head.parameters():
            p.requires_grad_(True)
    if disable_tail_envelope and hasattr(model, "_envelope_params_with_scale"):
        cls_env_ws = type(model)._envelope_params_with_scale

        def _gauss_only_env_ws(self_m, b_vec, t, phi):
            kp, bt, pi_t, mu_g, c2_q, c1_l, ts = cls_env_ws(self_m, b_vec, t, phi)
            return kp, bt, torch.zeros_like(pi_t), mu_g, c2_q, c1_l, ts

        model._envelope_params_with_scale = types.MethodType(_gauss_only_env_ws, model)  # type: ignore[method-assign]

    t_start = time.perf_counter()
    warm_opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-5)
    warm_sched = torch.optim.lr_scheduler.CosineAnnealingLR(warm_opt, T_max=ic_warmup, eta_min=5e-4)
    for _ in range(ic_warmup):
        model.train()
        warm_opt.zero_grad(set_to_none=True)
        phi_w, p0_w, lp0_w = sample_batch_phi_and_ic(16, sensor_x, OU_PARAM_RANGES, ic_x_nodes, is_ou=True, device=device)
        loss_w = compute_ic_loss_gibbs(model, ic_x_nodes.view(1, -1, 1).expand(16, -1, 1), lp0_w, p0_w, phi_w, ic_w_nodes)
        loss_w.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        warm_opt.step()
        warm_sched.step()

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8e-5)
    ema_state: dict[str, torch.Tensor] | None = None
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        phi, p0_ic, log_p0_ic = sample_batch_phi_and_ic(batch_size, sensor_x, OU_PARAM_RANGES, ic_x_nodes, is_ou=True, device=device)
        t_col = 0.02 + (t_max - 0.02) * torch.rand(batch_size, n_t, 1, device=device)
        is_gauss_row = ((phi.lambda_jump <= 1e-4) | (phi.alpha >= 1.95)).view(batch_size, 1, 1, 1)
        if type(model) is CompactifiedGibbsDeepONet:
            with torch.no_grad():
                b_col = model.encode_branch(phi)
                _, cp_col = model.compute_log_z_and_weights(t_col.detach(), phi, b_vec=b_col)
                _, _, _, mu_col, _, _ = model._envelope_params(b_col, t_col.detach(), phi)
                x_bulk_full, _, _ = model.sample_bulk_proposal(cp_col, n_x, mu=mu_col)
                x_bulk_full = x_bulk_full.clamp(-12.0, 12.0)

                n_bulk_g = max(1, int(round(0.75 * n_x)))
                n_flank_g = max(0, n_x - n_bulk_g)
                if n_flank_g > 0:
                    f_signs = torch.where(torch.rand(batch_size, n_t, n_flank_g, 1, device=device) < 0.5, -1.0, 1.0)
                    f_strata = (torch.arange(n_flank_g, device=device, dtype=x_bulk_full.dtype).view(1, 1, n_flank_g, 1) + torch.rand(batch_size, n_t, n_flank_g, 1, device=device, dtype=x_bulk_full.dtype)) / float(n_flank_g)
                    x_gauss_ou = torch.cat([x_bulk_full[:, :, :n_bulk_g, :], f_signs * (1.6 + 1.8 * f_strata)], dim=2)
                else:
                    x_gauss_ou = x_bulk_full

                n_bulk_levy = max(1, int(round(0.65 * n_x)))
                n_tail_levy = n_x - n_bulk_levy
                if n_tail_levy > 0:
                    signs = torch.where(torch.rand(batch_size, n_t, n_tail_levy, 1, device=device) < 0.5, -1.0, 1.0)
                    x_strata = (torch.arange(n_tail_levy, device=device, dtype=x_bulk_full.dtype).view(1, 1, n_tail_levy, 1) + torch.rand(batch_size, n_t, n_tail_levy, 1, device=device, dtype=x_bulk_full.dtype)) / float(n_tail_levy)
                    x_levy = torch.cat([x_bulk_full[:, :, :n_bulk_levy, :], signs * (3.0 + 8.0 * x_strata)], dim=2)
                else:
                    x_levy = x_bulk_full
                x_col = torch.where(is_gauss_row, x_gauss_ou, x_levy)
            x_col = x_col.detach().requires_grad_(True)
        else:
            x_col, _ = sample_collocation(batch_size, n_t, n_x, t_max, phi=phi, core_half_width=3.8 if is_box else 4.2, box_only=is_box, device=device)
            x_col = x_col.detach().requires_grad_(True)

        res_log, aux = compute_gauge_centered_log_pide_residual(
            model=model, x=x_col, t_slice=t_col, phi=phi, eps=eps, n_local=n_local, n_bulk=n_bulk,
            omega=omega, antithetic=antithetic, gauge_centering=gauge_centering,
        )
        if loss_mode == "direct_density_mse":
            # Multiply relative log-residual by normalized density p_hat -> suffers O(|x|^{-2(1+alpha)}) tail vanishing
            p_x = torch.exp(aux["log_px"].clamp(-40.0, 20.0))
            res_eff = p_x * res_log
            loss_pde = (res_eff * res_eff).mean()
        else:
            scale_w = torch.where(
                is_gauss_row,
                1.0 / (1.0 + 0.05 * (x_col.detach() ** 2)),
                torch.rsqrt(1.0 + 0.12 * (x_col.detach() ** 2)),
            )
            loss_pde = F.huber_loss(res_log * scale_w, torch.zeros_like(res_log), delta=4.0)

        loss_ic = compute_ic_loss_gibbs(model, ic_x_nodes.view(1, -1, 1).expand(batch_size, -1, 1), log_p0_ic, p0_ic, phi, ic_w_nodes)
        loss = loss_pde + 20.0 * loss_ic
        if not math.isfinite(loss.item()) or loss_pde.item() > 500.0:
            opt.zero_grad(set_to_none=True)
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if ep >= max(1, epochs // 3):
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
        if ep == epochs or ep % max(1, epochs // 3) == 0:
            print(f"[Abl/{label}] epoch {ep:3d}/{epochs} | total={loss.item():.4f} | {time.perf_counter()-t_start:.1f}s", flush=True)

    if ema_state is not None:
        model.load_state_dict(ema_state)

    train_s = time.perf_counter() - t_start

    # Evaluate cleanly across all 6 OU_CASES x 3 times matching Benchmark 0 exact evaluation grid
    x_eval = np.linspace(-12.0, 12.0, 601)
    t_evals = [0.5, 1.0, 1.5]
    rows = []
    for case in OU_CASES:
        phi_c = make_ou_phi(case, num_sensors, sensor_hw, device)
        kappa_true = case["alpha"] if (case["lam"] > 0.0 and case["alpha"] < 2.0) else None
        for tv in t_evals:
            p_true = analytical_ou_pdf(
                x_eval,
                t=tv,
                ou_rate=-case["a"],
                D=case["D"],
                alpha=case["alpha"],
                lambda_jump=case["lam"],
                p0_weights=(1.0,),
                p0_means=(case["m0"],),
                p0_stds=(case["s0"],),
            )
            p_pred, mass_w = predict_on_grid(model, phi_c, x_eval, tv, device=device)
            rows.append(compute_all_metrics(x_eval, p_pred, p_true, kappa_true=kappa_true, tail_range=(1e-6, 1e-2), whole_space_mass=mass_w))
    agg = aggregate_metrics(rows)
    return train_s, agg


def _make_ou_model(variant: str) -> torch.nn.Module:
    if variant == "box":
        return BoxTruncatedGibbsDeepONet(num_sensors=64, branch_hidden_dims=[80, 80], trunk_hidden_dims=[80, 80], latent_dim=48, fourier_features=16, box_half_width=4.0, t_max=1.5, n_quadrature=128)
    if variant == "ckm_uncal":
        mdl = CompactifiedGibbsDeepONet(num_sensors=64, branch_hidden_dims=[80, 80], trunk_hidden_dims=[80, 80], latent_dim=48, fourier_features=16, ell=2.0, drift_degree_gamma=1, t_max=1.5, n_quadrature=128, tail_exponent_correction=True, tail_scale_learnable=True)
        with torch.no_grad():
            mdl.tail_head[-1].bias[0] += 0.8
            mdl.tail_head[-1].bias[1] += 1.35
            mdl.tail_head[-1].bias[2] -= 1.1
        return mdl
    return CompactifiedGibbsDeepONet(num_sensors=64, branch_hidden_dims=[80, 80], trunk_hidden_dims=[80, 80], latent_dim=48, fourier_features=16, ell=2.0, drift_degree_gamma=1, t_max=1.5, n_quadrature=128)


def _train_1d_duffing_variant(
    label: str,
    ref_cache: dict[str, dict[float, np.ndarray]],
    epochs: int = 240,
    ic_warmup: int = 220,
    batch_size: int = 10,
    n_t: int = 4,
    n_x: int = 28,
    eps: float = 0.05,
    omega: float = 0.5,
    antithetic: bool = True,
    n_local: int = 8,
    n_bulk: int = 16,
    device: torch.device = torch.device("cpu"),
) -> tuple[float, dict]:
    """Train a 1D Nonlinear Duffing variant cleanly across quadrature/cutoff settings."""
    t_max = 2.0
    num_sensors, sensor_hw = 64, 5.0
    sensor_x = torch.linspace(-sensor_hw, sensor_hw, num_sensors, device=device)
    gl_n, gl_w, _, _ = gauss_legendre_1d(96, device=device)
    ic_x_nodes = gl_n * 6.0
    ic_w_nodes = (gl_w * 6.0).view(1, -1, 1)

    model = CompactifiedGibbsDeepONet(
        num_sensors=64, branch_hidden_dims=[80, 80], trunk_hidden_dims=[80, 80],
        latent_dim=48, fourier_features=16, ell=2.0, drift_degree_gamma=3,
        t_max=t_max, n_quadrature=128,
    ).to(device)

    t_start = time.perf_counter()
    warm_opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-5)
    warm_sched = torch.optim.lr_scheduler.CosineAnnealingLR(warm_opt, T_max=ic_warmup, eta_min=5e-4)
    for _ in range(ic_warmup):
        model.train()
        warm_opt.zero_grad(set_to_none=True)
        phi_w, p0_w, lp0_w = sample_batch_phi_and_ic(16, sensor_x, DUFFING_PARAM_RANGES, ic_x_nodes, is_ou=False, device=device)
        loss_w = compute_ic_loss_gibbs(model, ic_x_nodes.view(1, -1, 1).expand(16, -1, 1), lp0_w, p0_w, phi_w, ic_w_nodes)
        loss_w.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        warm_opt.step()
        warm_sched.step()

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8e-5)
    ema_state: dict[str, torch.Tensor] | None = None
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        phi, p0_ic, log_p0_ic = sample_batch_phi_and_ic(batch_size, sensor_x, DUFFING_PARAM_RANGES, ic_x_nodes, is_ou=False, device=device)
        t_col = 0.01 + (t_max - 0.01) * (
            ((torch.arange(n_t, device=device, dtype=torch.float32).view(1, n_t, 1) + torch.rand(batch_size, n_t, 1, device=device)) / float(n_t)) ** 1.15
        )
        is_ng = ((phi.lambda_jump <= 1e-6) | (phi.alpha >= 1.999)).view(batch_size, 1, 1, 1)
        with torch.no_grad():
            b_col = model.encode_branch(phi)
            _, cp_col = model.compute_log_z_and_weights(t_col.detach(), phi, b_vec=b_col)
            xb_all, _, _ = model.sample_bulk_proposal(cp_col, n_x, mu=0.0)
            n_bg = max(1, int(round(0.75 * n_x)))
            n_fg = max(0, n_x - n_bg)
            if n_fg > 0:
                gs = torch.where(torch.rand(batch_size, n_t, n_fg, 1, device=device) < 0.5, -1.0, 1.0)
                gf = (torch.arange(n_fg, device=device, dtype=xb_all.dtype).view(1, 1, n_fg, 1) + torch.rand(batch_size, n_t, n_fg, 1, device=device)) / float(n_fg)
                xg = torch.cat([xb_all[:, :, :n_bg, :].clamp(-2.2, 2.2), gs * (1.2 + 1.0 * gf)], dim=2)
            else:
                xg = xb_all.clamp(-2.2, 2.2)

            n_bl = max(1, int(round(0.55 * n_x)))
            n_sh = max(1, int(round(0.25 * n_x)))
            n_tl = max(0, n_x - n_bl - n_sh)
            ss = torch.where(torch.rand(batch_size, n_t, n_sh, 1, device=device) < 0.5, -1.0, 1.0)
            sf = (torch.arange(n_sh, device=device, dtype=xb_all.dtype).view(1, 1, n_sh, 1) + torch.rand(batch_size, n_t, n_sh, 1, device=device)) / float(n_sh)
            parts = [xb_all[:, :, :n_bl, :].clamp(-10.5, 10.5), ss * (1.5 + 3.0 * sf)]
            if n_tl > 0:
                ts = torch.where(torch.rand(batch_size, n_t, n_tl, 1, device=device) < 0.5, -1.0, 1.0)
                tf = (torch.arange(n_tl, device=device, dtype=xb_all.dtype).view(1, 1, n_tl, 1) + torch.rand(batch_size, n_t, n_tl, 1, device=device)) / float(n_tl)
                parts.append(ts * (4.5 + 6.0 * tf))
            xl = torch.cat(parts, dim=2)
            x_col = torch.where(is_ng, xg, xl)
        x_col = x_col.detach().requires_grad_(True)

        res_log, _ = compute_gauge_centered_log_pide_residual(
            model=model, x=x_col, t_slice=t_col, phi=phi, eps=eps, n_local=n_local, n_bulk=n_bulk,
            omega=omega, antithetic=antithetic, gauge_centering=True,
        )
        xd = x_col.detach()
        sw_g = 1.0 / (1.0 + 0.08 * (xd ** 2) + 0.008 * (xd ** 4))
        sw_l = 1.0 / (1.0 + 0.15 * (xd ** 2))
        sw = torch.where(is_ng, sw_g, sw_l)
        loss_pde = F.huber_loss(res_log * sw, torch.zeros_like(res_log), delta=3.0)
        loss_ic = compute_ic_loss_gibbs(model, ic_x_nodes.view(1, -1, 1).expand(batch_size, -1, 1), log_p0_ic, p0_ic, phi, ic_w_nodes)
        loss = loss_pde + 20.0 * loss_ic
        if not math.isfinite(loss.item()) or loss_pde.item() > 500.0:
            opt.zero_grad(set_to_none=True)
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if ep >= max(1, epochs // 3):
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
        if ep == epochs or ep % max(1, epochs // 3) == 0:
            print(f"[Abl/{label}] epoch {ep:3d}/{epochs} | total={loss.item():.4f} | {time.perf_counter()-t_start:.1f}s", flush=True)

    if ema_state is not None:
        model.load_state_dict(ema_state)
    train_s = time.perf_counter() - t_start

    x_eval = np.linspace(-12.0, 12.0, 601)
    rows = []
    for case in DUFFING_CASES:
        phi_c = make_duffing_phi(case, num_sensors, sensor_hw, device)
        kappa_true = (case["alpha"] + 2.0) if (case["lam"] > 0.0 and case["alpha"] < 2.0) else None
        for tv in (0.5, 1.0, 2.0):
            p_true = ref_cache[case["name"]][tv]
            p_pred, mass_w = predict_on_grid(model, phi_c, x_eval, tv, device=device)
            rows.append(compute_all_metrics(x_eval, p_pred, p_true, kappa_true=kappa_true, tail_range=(1e-6, 1e-2), whole_space_mass=mass_w))
    return train_s, aggregate_metrics(rows)


def _benchmark_dim_scaling(
    dims: list[int],
    device: torch.device,
) -> dict:
    """Ablation 4: Measure step latency (ms) and 150-epoch accuracy across d in {1,2,4,6} for Exact vs Hutchinson."""
    out = {"dims": dims, "exact_ms": [], "hutch_ms": [], "exact_tv": [], "hutch_tv": []}
    t_max = 1.5
    t_evals = [0.5, 1.0, 1.5]

    for d in dims:
        for mode_key, ms_list, tv_list in [("exact", out["exact_ms"], out["exact_tv"]), ("hutchinson", out["hutch_ms"], out["hutch_tv"])]:
            set_seed(42 + d)
            mdl = AlphaConditionedCouplingFlow(dim=d, num_params=6, n_layers=3, branch_hidden_dims=[48, 48], coupling_hidden_dims=[48, 48], latent_dim=32, drift_degree_gamma=1, t_max=t_max, use_student_t_base=True).to(device)
            opt = torch.optim.AdamW(mdl.parameters(), lr=1.5e-3, weight_decay=1e-5)

            step_times = []
            n_epochs = 90
            for ep in range(1, n_epochs + 1):
                phi = _sample_nd_batch(8, d, device)
                t_slice = 0.02 + (t_max - 0.02) * torch.rand(8, 4, 1, device=device)
                x_pde = _sample_nd_collocation(mdl, phi, t_slice, 24, d, is_flow=True, warmup_only=(ep <= 15))
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                ts0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                loss, _ = compute_nd_log_pide_loss(mdl, x_pde, t_slice, phi, eps=0.05, n_local=8, n_bulk=16, omega=0.5, laplacian_mode=mode_key, n_hutchinson=2)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 3.0)
                opt.step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                dt_ms = 1000.0 * (time.perf_counter() - ts0)
                if ep > 15:
                    step_times.append(dt_ms)

            med_ms = float(np.median(step_times))
            # For d==1 evaluate x_0 directly; for d>=2 evaluate (X_1+X_2)/sqrt(2) projection
            if d == 1:
                from src.coupling_flow import analytical_nd_coupled_ou_1d_projection_pdf
                mdl.eval()
                s_edges = np.linspace(-8.0, 8.0, 161)
                s_mids = 0.5 * (s_edges[:-1] + s_edges[1:])
                tvs = []
                for case in [{"a": 1.1, "c": 0.0, "D": 0.18, "alpha": 1.55, "lam": 0.30, "m0": 0.25, "s0": 0.55}]:
                    phi_c = _sample_nd_batch(1, 1, device)
                    phi_c.m0.fill_(case["m0"])
                    phi_c.s0.fill_(case["s0"])
                    phi_c.params.copy_(torch.tensor([[case["a"], case["c"], 0.0, case["D"], case["alpha"], case["lam"]]], device=device))
                    for tv in t_evals:
                        xs, _ = mdl.sample(80_000, torch.tensor([[[tv]]], device=device), phi_c)
                        x_np = xs.squeeze().cpu().numpy()
                        cnt_h, _ = np.histogram(x_np, bins=s_edges)
                        hist_p = cnt_h.astype(np.float64) / (len(x_np) * float(s_edges[1] - s_edges[0]))
                        p_ref = analytical_nd_coupled_ou_1d_projection_pdf(s_mids, tv, np.array([1.0]), np.array([case["m0"]]), np.array([case["s0"]]), case["a"], case["c"], case["D"], case["alpha"], case["lam"])
                        tvs.append(compute_all_metrics(s_mids, hist_p, p_ref)["tv_dist"])
                mean_tv = float(np.mean(tvs))
            else:
                _, agg_d = _evaluate_nd_model(mdl, f"scale_{mode_key}", d, t_evals, device)
                mean_tv = float(agg_d["proj_tv"])

            ms_list.append(med_ms)
            tv_list.append(mean_tv)
            print(f"[Abl/DimScale d={d} {mode_key:10s}] step={med_ms:.1f}ms | TV={mean_tv:.4f}", flush=True)

    return out


def _write_table5_latex(abl_data: dict, out_path: Path) -> None:
    metric_specs = [
        ("mass_violation", lambda v: f"{v:.2e}"),
        ("tv_dist", lambda v: f"{v:.4f}"),
        ("kl_div", lambda v: f"{v:.4f}"),
        ("tail_rel_l2", lambda v: f"{v:.3f}"),
        ("tail_exp_err", lambda v: f"{v:.3f}"),
    ]
    nd_specs = [
        ("mass_violation", lambda v: f"{v:.2e}"),
        ("proj_tv", lambda v: f"{v:.4f}"),
        ("proj_kl", lambda v: f"{v:.4f}"),
        ("proj_tail_rel_l2", lambda v: f"{v:.3f}"),
        ("rad_tail_exp_err", lambda v: f"{v:.3f}"),
    ]

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{\textbf{Systematic ablation studies across Loss Formulation, Nonlocal Quadrature \& Singularity Split $\varepsilon$, and Tail Inductive Bias ($d \in \{1, 4\}$).} Best quantitative cell per ablation block in \textbf{bold}, second best \underline{underlined} where applicable; primary configurations are shaded in gray.}",
        r"\label{tab:ablations}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\relax Study & Variant & Mass Viol. $\downarrow$ & TV $\downarrow$ & KL $\downarrow$ & Tail Rel-$L^2$ $\downarrow$ & Tail Exp Err. $\downarrow$ \\",
        r"\midrule",
    ]

    def _row(study: str, name: str, m: dict, ranks: dict, specs: list, highlight: bool = False) -> str:
        pre = r"\rowcolor{gray!10} " if highlight else r"\relax "
        cells = [format_ranked_cell(float(m.get(k, float("nan"))), k, fn, ranks) for k, fn in specs]
        return f"{pre}{study} & {name} & " + " & ".join(cells) + r" \\"

    a1 = abl_data["ablation1_loss"]
    r_a1 = compute_rank_thresholds([a1["gauge_centered_log"], a1["uncentered_log"], a1["direct_density_mse"]], metric_specs)
    lines.append(_row("1. Loss", r"\textbf{Gauge-Centered Log-PIDE}", a1["gauge_centered_log"], r_a1, metric_specs, highlight=True))
    lines.append(_row("", "Uncentered Log-PIDE", a1["uncentered_log"], r_a1, metric_specs))
    lines.append(_row("", "Direct Density PIDE MSE", a1["direct_density_mse"], r_a1, metric_specs))
    lines.append(r"\midrule")

    a2 = abl_data["ablation2_quadrature"]
    r_a2 = compute_rank_thresholds(
        [a2["mis_eps005"], a2["antithetic_only"], a2["naive_1ch"], a2["mis_eps001"], a2["mis_eps010"]],
        metric_specs,
    )
    lines.append(_row(r"2. Nonlocal (Duffing)", r"\textbf{Dual-Def. MIS ($\omega=0.5, \varepsilon=0.05$)}", a2["mis_eps005"], r_a2, metric_specs, highlight=True))
    lines.append(_row("", r"Antithetic-Only ($\omega=0.0$)", a2["antithetic_only"], r_a2, metric_specs))
    lines.append(_row("", r"Naive 1-Channel ($\omega=0.0$)", a2["naive_1ch"], r_a2, metric_specs))
    lines.append(_row("", r"MIS Cutoff $\varepsilon=0.01$", a2["mis_eps001"], r_a2, metric_specs))
    lines.append(_row("", r"MIS Cutoff $\varepsilon=0.10$", a2["mis_eps010"], r_a2, metric_specs))
    lines.append(r"\midrule")

    a3 = abl_data["ablation3_tail_bias"]
    r_a3_1d = compute_rank_thresholds([a3["ckm_1d"], a3["gauss_env_1d"], a3["box_1d"]], metric_specs)
    lines.append(_row("3. Tail Bias", r"\textbf{1D Compactified CKM}", a3["ckm_1d"], r_a3_1d, metric_specs, highlight=True))
    lines.append(_row("", r"1D Pure Gaussian Envelope ($\pi_{\mathrm{tail}}=0$)", a3["gauss_env_1d"], r_a3_1d, metric_specs))
    lines.append(_row("", r"1D Box-Truncated $[-4, 4]$", a3["box_1d"], r_a3_1d, metric_specs))
    if "flow_4d_student" in a3:
        s4, c4 = a3["flow_4d_student"], a3["flow_4d_gaussian"]
        r_a3_4d = compute_rank_thresholds([s4, c4], nd_specs)
        lines.append(_row("", r"\textbf{4D Student-$t$ Mixture Flow}", s4, r_a3_4d, nd_specs, highlight=True))
        lines.append(_row("", "4D Gaussian-Base Flow", c4, r_a3_4d, nd_specs))

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--ic-warmup", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--update-gauss-env-only", action="store_true")
    parser.add_argument("--update-a1-a2-only", action="store_true")
    parser.add_argument("--only-ablation1", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device("cuda")
    out_dir = ROOT / "results" / "milestone3"
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_json = out_dir / "ablations_summary.json"

    def _build_duffing_refs() -> dict[str, dict[float, np.ndarray]]:
        x_ev = np.linspace(-12.0, 12.0, 601)
        refs: dict[str, dict[float, np.ndarray]] = {}
        for case in DUFFING_CASES:
            m0, s0 = case["m0"], case["s0"]
            p0_fn = lambda x, m=m0, s=s0: np.exp(-0.5 * ((x - m) / s) ** 2) / (math.sqrt(2.0 * math.pi) * s)
            xr, rr = solve_1d_levy_pide_crank_nicolson(
                p0_fn=p0_fn, a=case["a"], b=case["b"], D=case["D"], alpha=case["alpha"], lambda_jump=case["lam"],
                t_eval=[0.5, 1.0, 2.0], x_max=20.0, nx=801, dt=0.004,
            )
            refs[case["name"]] = {tv: np.interp(x_ev, xr, rr[tv]) for tv in (0.5, 1.0, 2.0)}
        return refs

    def _sync_b3_to_a3(a3_dict: dict) -> None:
        b3_sum_path = out_dir / "benchmark3_highdim_summary.json"
        if b3_sum_path.exists():
            b3_rows = json.loads(b3_sum_path.read_text(encoding="utf-8")).get("summary", [])
            for r in b3_rows:
                if int(r["dim"]) == 4 and r["model"] == "SP-Levy-Flow":
                    a3_dict["flow_4d_student"] = r
                elif int(r["dim"]) == 4 and r["model"] == "Transition-CNF-ND":
                    a3_dict["flow_4d_gaussian"] = r

    if args.plot_only and sum_json.exists():
        abl_data = json.loads(sum_json.read_text(encoding="utf-8"))
        a1_gauge_agg = abl_data["ablation1_loss"]["gauge_centered_log"]
        uncentered_agg = abl_data["ablation1_loss"]["uncentered_log"]
        direct_agg = abl_data["ablation1_loss"]["direct_density_mse"]
        a2_mis_agg = abl_data["ablation2_quadrature"]["mis_eps005"]
        anti_agg = abl_data["ablation2_quadrature"]["antithetic_only"]
        naive_agg = abl_data["ablation2_quadrature"]["naive_1ch"]
        eps01_agg = abl_data["ablation2_quadrature"]["mis_eps001"]
        eps10_agg = abl_data["ablation2_quadrature"]["mis_eps010"]
        a3_data = abl_data["ablation3_tail_bias"]
        _sync_b3_to_a3(a3_data)
        base_agg = a3_data["ckm_1d"]
        gauss_1d_agg = a3_data["gauss_env_1d"]
        box_1d_agg = a3_data["box_1d"]
        a4_data = abl_data["ablation4_dim_scaling"]
    elif args.only_ablation1 and sum_json.exists():
        abl_data = json.loads(sum_json.read_text(encoding="utf-8"))
        a1_epochs = max(args.epochs, 280)
        set_seed(args.seed)
        _, a1_gauge_agg = _train_1d_ou_variant(_make_ou_model("ckm_uncal"), "A1-GaugeLog", epochs=a1_epochs, ic_warmup=args.ic_warmup, n_local=32, n_bulk=48, eps=0.05, omega=0.5, antithetic=True, gauge_centering=True, loss_mode="log_huber", device=device)
        set_seed(args.seed)
        _, uncentered_agg = _train_1d_ou_variant(_make_ou_model("ckm_uncal"), "A1-Uncentered", epochs=a1_epochs, ic_warmup=args.ic_warmup, n_local=32, n_bulk=48, eps=0.05, omega=0.5, antithetic=True, gauge_centering=False, loss_mode="log_huber", device=device)
        set_seed(args.seed)
        _, direct_agg = _train_1d_ou_variant(_make_ou_model("ckm_uncal"), "A1-DirectDens", epochs=a1_epochs, ic_warmup=args.ic_warmup, n_local=32, n_bulk=48, eps=0.05, omega=0.5, antithetic=True, gauge_centering=True, loss_mode="direct_density_mse", device=device)

        a3_data = abl_data["ablation3_tail_bias"]
        _sync_b3_to_a3(a3_data)
        base_agg = a3_data["ckm_1d"]
        gauss_1d_agg = a3_data["gauss_env_1d"]
        box_1d_agg = a3_data["box_1d"]
        a2_mis_agg = abl_data["ablation2_quadrature"]["mis_eps005"]
        anti_agg = abl_data["ablation2_quadrature"]["antithetic_only"]
        naive_agg = abl_data["ablation2_quadrature"]["naive_1ch"]
        eps01_agg = abl_data["ablation2_quadrature"]["mis_eps001"]
        eps10_agg = abl_data["ablation2_quadrature"]["mis_eps010"]
        a4_data = abl_data["ablation4_dim_scaling"]
        abl_data["ablation1_loss"] = {"gauge_centered_log": a1_gauge_agg, "uncentered_log": uncentered_agg, "direct_density_mse": direct_agg}
        abl_data["ablation3_tail_bias"] = a3_data
    elif args.update_a1_a2_only and sum_json.exists():
        abl_data = json.loads(sum_json.read_text(encoding="utf-8"))
        duff_refs = _build_duffing_refs()
        set_seed(args.seed)
        _, base_agg = _train_1d_ou_variant(_make_ou_model("ckm"), "Base-LogMIS", epochs=args.epochs, ic_warmup=args.ic_warmup, eps=0.05, omega=0.5, antithetic=True, gauge_centering=True, loss_mode="log_huber", device=device)

        set_seed(args.seed)
        _, a1_gauge_agg = _train_1d_ou_variant(_make_ou_model("ckm_uncal"), "A1-GaugeLog", epochs=args.epochs, ic_warmup=args.ic_warmup, n_local=32, n_bulk=48, eps=0.05, omega=0.5, antithetic=True, gauge_centering=True, loss_mode="log_huber", device=device)
        set_seed(args.seed)
        _, uncentered_agg = _train_1d_ou_variant(_make_ou_model("ckm_uncal"), "A1-Uncentered", epochs=args.epochs, ic_warmup=args.ic_warmup, n_local=32, n_bulk=48, eps=0.05, omega=0.5, antithetic=True, gauge_centering=False, loss_mode="log_huber", device=device)
        set_seed(args.seed)
        _, direct_agg = _train_1d_ou_variant(_make_ou_model("ckm_uncal"), "A1-DirectDens", epochs=args.epochs, ic_warmup=args.ic_warmup, n_local=32, n_bulk=48, eps=0.05, omega=0.5, antithetic=True, gauge_centering=True, loss_mode="direct_density_mse", device=device)

        set_seed(args.seed)
        _, a2_mis_agg = _train_1d_duffing_variant("A2-MIS0.05-Duff", duff_refs, epochs=200, ic_warmup=200, eps=0.05, omega=0.5, antithetic=True, n_local=8, n_bulk=16, device=device)
        set_seed(args.seed)
        _, anti_agg = _train_1d_duffing_variant("A2-Anti-Duff", duff_refs, epochs=200, ic_warmup=200, eps=0.05, omega=0.0, antithetic=True, n_local=16, n_bulk=0, device=device)
        set_seed(args.seed)
        _, naive_agg = _train_1d_duffing_variant("A2-Naive-Duff", duff_refs, epochs=200, ic_warmup=200, eps=0.05, omega=0.0, antithetic=False, n_local=16, n_bulk=0, device=device)
        set_seed(args.seed)
        _, eps01_agg = _train_1d_duffing_variant("A2-Eps0.01-Duff", duff_refs, epochs=200, ic_warmup=200, eps=0.01, omega=0.5, antithetic=True, n_local=8, n_bulk=16, device=device)
        set_seed(args.seed)
        _, eps10_agg = _train_1d_duffing_variant("A2-Eps0.10-Duff", duff_refs, epochs=200, ic_warmup=200, eps=0.10, omega=0.5, antithetic=True, n_local=8, n_bulk=16, device=device)

        a3_data = abl_data["ablation3_tail_bias"]
        a3_data["ckm_1d"] = base_agg
        _sync_b3_to_a3(a3_data)
        gauss_1d_agg = a3_data["gauss_env_1d"]
        box_1d_agg = a3_data["box_1d"]
        a4_data = abl_data["ablation4_dim_scaling"]
        abl_data["ablation1_loss"] = {"gauge_centered_log": a1_gauge_agg, "uncentered_log": uncentered_agg, "direct_density_mse": direct_agg}
        abl_data["ablation2_quadrature"] = {"mis_eps005": a2_mis_agg, "antithetic_only": anti_agg, "naive_1ch": naive_agg, "mis_eps001": eps01_agg, "mis_eps010": eps10_agg}
        abl_data["ablation3_tail_bias"] = a3_data
    elif args.update_gauss_env_only and sum_json.exists():
        abl_data = json.loads(sum_json.read_text(encoding="utf-8"))
        set_seed(args.seed)
        _, gauss_1d_agg = _train_1d_ou_variant(_make_ou_model("ckm"), "A3-GaussEnv1D", epochs=args.epochs, ic_warmup=args.ic_warmup, disable_tail_envelope=True, device=device)
        abl_data["ablation3_tail_bias"]["gauss_env_1d"] = gauss_1d_agg
        base_agg = abl_data["ablation3_tail_bias"]["ckm_1d"]
        a1_gauge_agg = abl_data["ablation1_loss"]["gauge_centered_log"]
        uncentered_agg = abl_data["ablation1_loss"]["uncentered_log"]
        direct_agg = abl_data["ablation1_loss"]["direct_density_mse"]
        a2_mis_agg = abl_data["ablation2_quadrature"]["mis_eps005"]
        anti_agg = abl_data["ablation2_quadrature"]["antithetic_only"]
        naive_agg = abl_data["ablation2_quadrature"]["naive_1ch"]
        eps01_agg = abl_data["ablation2_quadrature"]["mis_eps001"]
        eps10_agg = abl_data["ablation2_quadrature"]["mis_eps010"]
        box_1d_agg = abl_data["ablation3_tail_bias"]["box_1d"]
        a3_data = abl_data["ablation3_tail_bias"]
        a4_data = abl_data["ablation4_dim_scaling"]
    else:
        duff_refs = _build_duffing_refs()
        # Shared baseline run (seed=42): Gauge-Centered Log-PIDE + MIS(omega=0.5, eps=0.05) + Compactified CKM
        set_seed(args.seed)
        _, base_agg = _train_1d_ou_variant(_make_ou_model("ckm"), "Base-LogMIS", epochs=args.epochs, ic_warmup=args.ic_warmup, eps=0.05, omega=0.5, antithetic=True, gauge_centering=True, loss_mode="log_huber", device=device)

        # Ablation 1 (uncalibrated tail_head initialization): Gauge-Centered vs Uncentered vs Direct Density MSE
        set_seed(args.seed)
        _, a1_gauge_agg = _train_1d_ou_variant(_make_ou_model("ckm_uncal"), "A1-GaugeLog", epochs=args.epochs, ic_warmup=args.ic_warmup, n_local=32, n_bulk=48, eps=0.05, omega=0.5, antithetic=True, gauge_centering=True, loss_mode="log_huber", device=device)
        set_seed(args.seed)
        _, uncentered_agg = _train_1d_ou_variant(_make_ou_model("ckm_uncal"), "A1-Uncentered", epochs=args.epochs, ic_warmup=args.ic_warmup, n_local=32, n_bulk=48, eps=0.05, omega=0.5, antithetic=True, gauge_centering=False, loss_mode="log_huber", device=device)
        set_seed(args.seed)
        _, direct_agg = _train_1d_ou_variant(_make_ou_model("ckm_uncal"), "A1-DirectDens", epochs=args.epochs, ic_warmup=args.ic_warmup, n_local=32, n_bulk=48, eps=0.05, omega=0.5, antithetic=True, gauge_centering=True, loss_mode="direct_density_mse", device=device)

        # Ablation 2 (1D Nonlinear Duffing): MIS vs Antithetic-only, Naive 1-channel, and eps in {0.01, 0.10}
        set_seed(args.seed)
        _, a2_mis_agg = _train_1d_duffing_variant("A2-MIS0.05-Duff", duff_refs, epochs=200, ic_warmup=200, eps=0.05, omega=0.5, antithetic=True, n_local=8, n_bulk=16, device=device)
        set_seed(args.seed)
        _, anti_agg = _train_1d_duffing_variant("A2-Anti-Duff", duff_refs, epochs=200, ic_warmup=200, eps=0.05, omega=0.0, antithetic=True, n_local=16, n_bulk=0, device=device)
        set_seed(args.seed)
        _, naive_agg = _train_1d_duffing_variant("A2-Naive-Duff", duff_refs, epochs=200, ic_warmup=200, eps=0.05, omega=0.0, antithetic=False, n_local=16, n_bulk=0, device=device)
        set_seed(args.seed)
        _, eps01_agg = _train_1d_duffing_variant("A2-Eps0.01-Duff", duff_refs, epochs=200, ic_warmup=200, eps=0.01, omega=0.5, antithetic=True, n_local=8, n_bulk=16, device=device)
        set_seed(args.seed)
        _, eps10_agg = _train_1d_duffing_variant("A2-Eps0.10-Duff", duff_refs, epochs=200, ic_warmup=200, eps=0.10, omega=0.5, antithetic=True, n_local=8, n_bulk=16, device=device)

        # Ablation 3: Tail Inductive Bias (1D Pure Gaussian Envelope & Box-Truncated + load 4D flow results)
        set_seed(args.seed)
        _, gauss_1d_agg = _train_1d_ou_variant(_make_ou_model("ckm"), "A3-GaussEnv1D", epochs=args.epochs, ic_warmup=args.ic_warmup, disable_tail_envelope=True, device=device)
        set_seed(args.seed)
        _, box_1d_agg = _train_1d_ou_variant(_make_ou_model("box"), "A3-Box1D", epochs=args.epochs, ic_warmup=args.ic_warmup, device=device)

        a3_data: dict = {"ckm_1d": base_agg, "gauss_env_1d": gauss_1d_agg, "box_1d": box_1d_agg}
        _sync_b3_to_a3(a3_data)

        # Ablation 4: Dimensional Scaling d in {1, 2, 4, 6} Exact vs Hutchinson
        a4_data = _benchmark_dim_scaling([1, 2, 4, 6], device)

        abl_data = {
            "ablation1_loss": {"gauge_centered_log": a1_gauge_agg, "uncentered_log": uncentered_agg, "direct_density_mse": direct_agg},
            "ablation2_quadrature": {"mis_eps005": a2_mis_agg, "antithetic_only": anti_agg, "naive_1ch": naive_agg, "mis_eps001": eps01_agg, "mis_eps010": eps10_agg},
            "ablation3_tail_bias": a3_data,
            "ablation4_dim_scaling": a4_data,
        }
    if not args.plot_only:
        with (out_dir / "ablations_summary.json").open("w", encoding="utf-8") as f:
            json.dump(abl_data, f, indent=2)
        _write_table5_latex(abl_data, out_dir / "table5_ablations.tex")

    def _load_or_build_fig10_cache() -> dict[str, np.ndarray]:
        cache_path = ROOT / "results" / "revision" / "_plot_cache" / "fig10_ablations_cache.npz"
        existing: dict[str, np.ndarray] | None = None
        if cache_path.exists():
            raw_c = np.load(cache_path)
            existing = {k: raw_c[k] for k in raw_c.files}
            if int(existing.get("schema_version", np.array([0]))[0]) == 2:
                return existing

        from src.levy_quadrature import levy_stable_c1

        def _compute_parseval_2d_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            a_v, D_v, lam_v, t_v = -1.0, 0.15, 0.30, 1.0
            edges_k = np.linspace(0.0, 45.0, 46)
            gl_kn, gl_kw = np.polynomial.legendre.leggauss(24)
            k_vec = np.concatenate([0.5 * (a0 + b0) + 0.5 * (b0 - a0) * gl_kn for a0, b0 in zip(edges_k[:-1], edges_k[1:])])
            wk_vec = np.concatenate([0.5 * (b0 - a0) * gl_kw for a0, b0 in zip(edges_k[:-1], edges_k[1:])])
            vw = (D_v / (-2.0 * a_v)) * (1.0 - math.exp(2.0 * a_v * t_v))
            e1 = math.exp(a_v * t_v)
            gl64_n, gl64_w = np.polynomial.legendre.leggauss(64)
            r_01 = 0.5 * (gl64_n + 1.0)
            w_01 = 0.5 * gl64_w

            eps_g = np.geomspace(0.005, 0.20, 36)
            alpha_g = np.linspace(1.15, 1.95, 33)
            tay_l2 = np.zeros((len(alpha_g), len(eps_g)), dtype=np.float64)
            stiff_n = np.zeros((len(alpha_g), len(eps_g)), dtype=np.float64)
            for i_al, al_v in enumerate(alpha_g):
                c1_v = float(levy_stable_c1(torch.tensor(al_v, dtype=torch.float64)).item())
                sl_v = (lam_v / (-al_v * a_v)) * (1.0 - math.exp(al_v * a_v * t_v))
                phi_k = np.exp(-0.5 * ((k_vec * e1 * 0.6) ** 2 + vw * (k_vec ** 2)) - sl_v * (k_vec ** al_v))
                q_rem = 2.0 / (4.0 - al_v)
                for j_ep, ep_v in enumerate(eps_g):
                    y_r = ep_v * (r_01[None, :] ** q_rem)
                    dy_r = ep_v * q_rem * (r_01[None, :] ** (q_rem - 1.0))
                    u_r = 0.5 * k_vec[:, None] * y_r
                    diff_u = np.where(
                        u_r < 1e-3,
                        (u_r ** 4) / 3.0 - (2.0 / 45.0) * (u_r ** 6) + (u_r ** 8) / 315.0,
                        (u_r ** 2) - (np.sin(u_r) ** 2),
                    )
                    rem_k = 4.0 * lam_v * c1_v * np.sum(diff_u * (y_r ** (-1.0 - al_v)) * dy_r * w_01[None, :], axis=1)
                    tay_l2[i_al, j_ep] = math.sqrt(float(np.sum((phi_k * rem_k) ** 2 * wk_vec)) / math.pi)
                    stiff_n[i_al, j_ep] = (2.0 * c1_v / al_v) * (ep_v ** (-al_v))
            return eps_g, alpha_g, tay_l2, stiff_n

        if existing is not None and int(existing.get("schema_version", np.array([0]))[0]) == 1:
            eps_grid_2d, alpha_grid_2d, taylor_err_2d, stiff_norm_2d = _compute_parseval_2d_grid()
            existing["schema_version"] = np.array([2], dtype=np.int64)
            existing["eps_grid_2d"] = eps_grid_2d
            existing["alpha_grid_2d"] = alpha_grid_2d
            existing["taylor_err_2d"] = taylor_err_2d
            existing["stiff_norm_2d"] = stiff_norm_2d
            np.savez_compressed(cache_path, **existing)
            return existing

        from experiments.run_benchmark3_highdim_and_inverse import (
            BASE_M0,
            TEST_CASES_ND,
            _eval_flow_marginal_quad,
            _make_ortho_quadrature,
            _make_test_nd_phi,
        )
        from src.coupling_flow import analytical_nd_coupled_ou_1d_projection_pdf

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        print("[Fig 10] Building deterministic cache fig10_ablations_cache.npz ...", flush=True)

        # 1. Study 1 (1D OU spatial tail profiles on heavy-tailed symmetric case at t=1.5)
        c_ou = OU_CASES[2] if (len(OU_CASES) > 2 and OU_CASES[2]["alpha"] < 2.0 and OU_CASES[2]["lam"] > 0.0) else {
            "name": "OU-Heavy-Sym", "a": -1.0, "b": 0.0, "D": 0.20, "alpha": 1.50, "lam": 0.30, "m0": 0.0, "s0": 0.60,
        }
        c_ou_sym = dict(c_ou)
        c_ou_sym["m0"] = 0.0
        x_full = np.linspace(-12.0, 12.0, 601)
        mid_i = len(x_full) // 2
        x_pos = x_full[mid_i:]

        def _sym_wing(p_arr: np.ndarray) -> np.ndarray:
            return 0.5 * (p_arr[mid_i:] + p_arr[mid_i::-1])

        p_ou_full = analytical_ou_pdf(
            x_full, t=1.5, ou_rate=-c_ou_sym["a"], D=c_ou_sym["D"], alpha=c_ou_sym["alpha"],
            lambda_jump=c_ou_sym["lam"], p0_weights=(1.0,), p0_means=(0.0,), p0_stds=(c_ou_sym["s0"],),
        )
        p_ou_pos = _sym_wing(p_ou_full)
        phi_ou_t = make_ou_phi(c_ou_sym, 64, 5.0, device)

        # Calibrated B0 checkpoint
        mdl_cal = CompactifiedGibbsDeepONet(
            num_sensors=64, branch_hidden_dims=[80, 80], trunk_hidden_dims=[80, 80],
            latent_dim=48, fourier_features=16, ell=2.0, drift_degree_gamma=1, t_max=1.5,
            n_quadrature=128, tail_exponent_correction=False,
        ).to(device)
        b0_ckpt = ROOT / "results" / "milestone1" / "b0_sp_levy_deeponet.pt"
        mdl_cal.load_state_dict(torch.load(b0_ckpt, map_location=device, weights_only=True))
        p_cal_full, _ = predict_on_grid(mdl_cal, phi_ou_t, x_full, 1.5, device=device)

        # Exact Study-1 trained variants matching main() seed=42 configuration
        def _run_a1_profile(lbl: str, gauge_c: bool, l_mode: str) -> np.ndarray:
            set_seed(args.seed)
            m_var = _make_ou_model("ckm_uncal").to(device)
            _train_1d_ou_variant(
                m_var, lbl, epochs=args.epochs, ic_warmup=args.ic_warmup,
                n_local=32, n_bulk=48, eps=0.05, omega=0.5, antithetic=True,
                gauge_centering=gauge_c, loss_mode=l_mode, device=device,
            )
            pv, _ = predict_on_grid(m_var, phi_ou_t, x_full, 1.5, device=device)
            return _sym_wing(pv)

        p_gauge_pos = _run_a1_profile("A1Cache-Gauge", True, "log_huber")
        p_uncen_pos = _run_a1_profile("A1Cache-Uncen", False, "log_huber")
        p_direct_pos = _run_a1_profile("A1Cache-Direct", True, "direct_density_mse")

        # 2. Study 2 Exact Cancellation-Free Global L2 Fourier-Parseval (eps, alpha) grid
        eps_grid_2d, alpha_grid_2d, taylor_err_2d, stiff_norm_2d = _compute_parseval_2d_grid()

        # 3. Study 3 Real Peak-Normalized Wing Profiles (4D Student-t vs 4D Gauss Flow + 1D Box [-4,4])
        c4_a = TEST_CASES_ND[0]
        phi_4a = _make_test_nd_phi(c4_a, 4, device)
        u4, quad4 = _make_ortho_quadrature(4, device)
        s_wing_neg_pos = np.linspace(-7.5, 7.5, 151)
        m_half = len(s_wing_neg_pos) // 2
        r_wing = s_wing_neg_pos[m_half:]

        p_exact_4u = analytical_nd_coupled_ou_1d_projection_pdf(
            s_wing_neg_pos, 1.5, u4, c4_a["m0_scale"] * BASE_M0[:4], np.full(4, c4_a["s0"]),
            c4_a["a"], c4_a["c"], c4_a["D"], c4_a["alpha"], c4_a["lam"],
        )
        mdl_4_st = AlphaConditionedCouplingFlow(
            dim=4, num_params=6, n_layers=4, branch_hidden_dims=[64, 64], coupling_hidden_dims=[64, 64],
            latent_dim=48, drift_degree_gamma=1, t_max=1.5, use_student_t_base=True,
        ).to(device)
        mdl_4_st.load_state_dict(torch.load(out_dir / "b3_4d_sp_levy_flow.pt", map_location=device, weights_only=True))
        mdl_4_st.eval()
        p_4_st = _eval_flow_marginal_quad(mdl_4_st, phi_4a, 1.5, s_wing_neg_pos, quad4)

        mdl_4_ga = AlphaConditionedCouplingFlow(
            dim=4, num_params=6, n_layers=4, branch_hidden_dims=[64, 64], coupling_hidden_dims=[64, 64],
            latent_dim=48, drift_degree_gamma=1, t_max=1.5, use_student_t_base=False,
        ).to(device)
        mdl_4_ga.load_state_dict(torch.load(out_dir / "b3_4d_transition_cnf_nd.pt", map_location=device, weights_only=True))
        mdl_4_ga.eval()
        p_4_ga = _eval_flow_marginal_quad(mdl_4_ga, phi_4a, 1.5, s_wing_neg_pos, quad4)

        def _wing_norm(p_s: np.ndarray) -> np.ndarray:
            w_s = 0.5 * (p_s[m_half:] + p_s[m_half::-1])
            return w_s / max(float(w_s[0]), 1e-30)

        # 1D Box [-4, 4] from B0 checkpoint evaluated symmetrically around 0
        mdl_box_b0 = BoxTruncatedGibbsDeepONet(
            num_sensors=64, branch_hidden_dims=[80, 80], trunk_hidden_dims=[80, 80],
            latent_dim=48, fourier_features=16, box_half_width=4.0, t_max=1.5, n_quadrature=128,
            param_center=(-1.0, 0.0, 0.25, 1.65, 0.20), param_scale=(0.5, 1.0, 0.15, 0.35, 0.20),
        ).to(device)
        mdl_box_b0.load_state_dict(torch.load(ROOT / "results" / "milestone1" / "b0_box_truncated_log.pt", map_location=device, weights_only=True))
        p_box_full, _ = predict_on_grid(mdl_box_b0, phi_ou_t, s_wing_neg_pos, 1.5, device=device)
        p_1d_box_w = _wing_norm(p_box_full)

        cache_dict = {
            "schema_version": np.array([2], dtype=np.int64),
            "x_pos": x_pos,
            "p_ou_pos": p_ou_pos,
            "p_cal_pos": _sym_wing(p_cal_full),
            "p_gauge_pos": p_gauge_pos,
            "p_uncen_pos": p_uncen_pos,
            "p_direct_pos": p_direct_pos,
            "eps_grid_2d": eps_grid_2d,
            "alpha_grid_2d": alpha_grid_2d,
            "taylor_err_2d": taylor_err_2d,
            "stiff_norm_2d": stiff_norm_2d,
            "r_wing": r_wing,
            "p_4d_exact_w": _wing_norm(p_exact_4u),
            "p_4d_stud_w": _wing_norm(p_4_st),
            "p_4d_gauss_w": _wing_norm(p_4_ga),
            "p_1d_box_w": p_1d_box_w,
        }
        np.savez_compressed(cache_path, **cache_dict)
        print(f"[Fig 10] Saved plot cache to {cache_path}", flush=True)
        return cache_dict

    # =========================================================================
    # Plot Figure 10 (manuscript fig:ablations): Applied-math 2x2 diagnostic plate
    # =========================================================================
    import matplotlib.patheffects as pe
    import matplotlib.ticker as mticker
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    from matplotlib.lines import Line2D

    f10_cache = _load_or_build_fig10_cache()
    part3_path = ROOT / "results" / "revision" / "part3_quad_and_taylor.json"
    jcp_add_path = ROOT / "results" / "revision" / "jcp_review_additions.json"
    part3_data = json.loads(part3_path.read_text(encoding="utf-8"))
    jcp_add_data = json.loads(jcp_add_path.read_text(encoding="utf-8"))

    fig, _dummy_ax, pal = fig_utils.make_paper_figure(
        nrows=1, ncols=1, aspect=0.72, style_fn=pub_style.apply_pub_style
    )
    fig.clf()
    fig.set_layout_engine(None)
    fig.set_size_inches(fig_utils.PAPER_WIDTH_IN, fig_utils.PAPER_WIDTH_IN * 0.72)

    from mpl_toolkits.axes_grid1 import make_axes_locatable

    gs_main = GridSpec(
        2, 2, figure=fig,
        left=0.095, right=0.925, top=0.935, bottom=0.082, wspace=0.44, hspace=0.44,
    )
    gs_10 = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_main[1, 0], width_ratios=[1.05, 1.0], wspace=0.54)
    gs_11 = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_main[1, 1], height_ratios=[1.55, 1.0], hspace=0.22)

    ax_a = fig.add_subplot(gs_main[0, 0])
    ax_b = fig.add_subplot(gs_main[0, 1])
    ax_c1 = fig.add_subplot(gs_10[0])
    ax_c2 = fig.add_subplot(gs_10[1])
    ax_d = fig.add_subplot(gs_11[0])
    ax_d_sub = fig.add_subplot(gs_11[1], sharex=ax_d)

    for ax_cur in (ax_a, ax_b, ax_c1, ax_c2, ax_d, ax_d_sub):
        ax_cur.tick_params(colors="#000000", which="both", labelsize=6.5)
        ax_cur.xaxis.label.set_size(7.4)
        ax_cur.yaxis.label.set_size(7.4)
        ax_cur.title.set_size(7.9)
        ax_cur.title.set_color("#000000")

    # -------------------------------------------------------------------------
    # Panel (a): Real 1D OU Spatial Tail Ratio + Gradient Weight Decay (twinx)
    # -------------------------------------------------------------------------
    x_pos = f10_cache["x_pos"]
    p_ref_pos = np.maximum(f10_cache["p_ou_pos"], 1e-30)
    r_cal = np.maximum(f10_cache["p_cal_pos"], 1e-30) / p_ref_pos
    r_gauge = np.maximum(f10_cache["p_gauge_pos"], 1e-30) / p_ref_pos
    r_uncen = np.maximum(f10_cache["p_uncen_pos"], 1e-30) / p_ref_pos
    r_direct = np.maximum(f10_cache["p_direct_pos"], 1e-30) / p_ref_pos

    w_log = 1.0 / (1.0 + 0.12 * (x_pos ** 2))
    w_mse = (p_ref_pos / max(float(p_ref_pos[0]), 1e-30)) ** 2

    ax_a.axhline(1.0, color="#000000", ls=":", lw=0.75, alpha=0.65, zorder=2)

    ax_a.semilogy(x_pos, r_direct, color="#D55E00", ls="-.", lw=1.35, label="Direct MSE", zorder=5)
    ax_a.semilogy(x_pos, r_uncen, color="#64748B", ls="--", lw=1.20, label="Uncentered log", zorder=4)
    ax_a.semilogy(x_pos, r_cal, color="#009E73", ls="-", lw=1.20, label="Calibrated CKM", zorder=5)
    (l_ag,) = ax_a.semilogy(x_pos, r_gauge, color="#0072B2", ls="-", lw=1.80, label="Gauge-centered log", zorder=7)
    l_ag.set_path_effects([pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()])

    ax_a.set_xlim(0.0, 12.0)
    ax_a.set_ylim(0.28, 7.2)
    ax_a.set_yticks([0.4, 1.0, 2.5])
    ax_a.set_yticklabels(["0.4", "1", "2.5"])
    ax_a.yaxis.set_minor_locator(mticker.NullLocator())
    ax_a.set_ylabel(r"Density ratio $\hat{p}(|x|)/p(|x|)$")
    ax_a.set_xlabel(r"Radius $|x|$ ($t=1.5,\,\alpha=1.5$)")
    ax_a.set_title("Loss tail ratio & gradient decay (1D OU)", pad=5, color=pal["black"])

    ax_a_tw = ax_a.twinx()
    ax_a_tw.semilogy(x_pos, np.maximum(w_mse, 1e-8), color="#9A3412", ls=":", lw=0.85, alpha=0.48, zorder=3)
    ax_a_tw.semilogy(x_pos, w_log, color="#0072B2", ls=":", lw=0.85, alpha=0.48, zorder=3)
    ax_a.set_xticks([0, 4, 8, 12])
    ax_a_tw.set_ylim(1e-7, 80.0)
    ax_a_tw.set_yticks([1e-6, 1e-3, 1e0])
    ax_a_tw.yaxis.set_minor_locator(mticker.NullLocator())
    ax_a_tw.tick_params(axis="y", labelsize=5.8, colors="#000000", pad=1.2)
    ax_a_tw.spines["top"].set_visible(False)
    ax_a_tw.spines["left"].set_visible(False)
    ax_a_tw.grid(False)
    ax_a_tw.set_ylabel(r"$w_{\mathrm{eff}}/w_{\mathrm{eff}}(0)$ (dotted)", fontsize=6.8, color="#000000", labelpad=1.5)

    ax_a.legend(loc="upper center", ncol=2, frameon=False, fontsize=4.9, handlelength=1.20, columnspacing=0.60, handletextpad=0.30, borderpad=0.10)
    ax_a.text(7.5, 0.35, r"$w_{\mathrm{MSE}}\propto p^2$", fontsize=5.1, color="#000000", ha="center", va="center")
    fig_utils.add_panel_tag(ax_a, label="(a)", x=-0.20, y=1.12)

    # -------------------------------------------------------------------------
    # Panel (b): 2D Global L2 Parseval Small-Jump (eps, alpha) Phase Diagram
    # -------------------------------------------------------------------------
    ep_2d = f10_cache["eps_grid_2d"]
    al_2d = f10_cache["alpha_grid_2d"]
    log_tay = np.log10(np.maximum(f10_cache["taylor_err_2d"], 1e-12))
    stiff_2d = f10_cache["stiff_norm_2d"]
    EP, AL_G = np.meshgrid(ep_2d, al_2d)

    lvl_t = np.linspace(-7.5, -2.8, 16)
    cf_ab = ax_b.contourf(EP, AL_G, np.clip(log_tay, -7.5, -2.8), levels=lvl_t, cmap="YlGnBu_r", extend="both", alpha=0.48, zorder=0)
    cs_err = ax_b.contour(EP, AL_G, log_tay, levels=[-5.5, -4.5, -3.5], colors="#000000", linestyles="-", linewidths=0.72, zorder=2)
    txt_e10 = ax_b.clabel(cs_err, inline=True, fontsize=5.0, fmt="%.1f", colors="#000000", manual=[(0.017, 1.28), (0.045, 1.25), (0.115, 1.24)])
    fig_utils.upright_clabels(txt_e10)
    for t_c in txt_e10:
        t_c.set_rotation(0.0)
        t_c.set_path_effects([pe.Stroke(linewidth=1.8, foreground="white"), pe.Normal()])

    cs_st = ax_b.contour(EP, AL_G, stiff_2d, levels=[5.0, 15.0, 75.0], colors="#D55E00", linestyles="--", linewidths=0.95, zorder=3)
    txt_s10 = ax_b.clabel(cs_st, inline=True, fontsize=5.0, fmt="%g", colors="#000000", manual=[(0.165, 1.38), (0.092, 1.68), (0.028, 1.66)])
    fig_utils.upright_clabels(txt_s10)
    for t_c in txt_s10:
        t_c.set_rotation(0.0)
        t_c.set_path_effects([pe.Stroke(linewidth=1.8, foreground="white"), pe.Normal()])

    divider_b = make_axes_locatable(ax_b)
    cax_b = divider_b.append_axes("right", size="4.2%", pad=0.06)
    cb_b = fig.colorbar(cf_ab, cax=cax_b, ticks=[-7.0, -5.0, -3.0])
    cb_b.ax.set_yticklabels(["-7", "-5", "-3"], fontsize=5.6, color="#000000")
    cb_b.ax.tick_params(length=2.2, pad=1.5, colors="#000000")
    cb_b.outline.set_linewidth(0.55)
    cb_b.set_label(r"$\log_{10}\|R_\varepsilon\|_{L^2}$", fontsize=6.4, color="#000000", labelpad=2.0)

    # Overlay empirical 1D Duffing MIS operating locus at alpha=1.5
    eps_op = np.array([0.01, 0.05, 0.10])
    al_op = np.array([1.50, 1.50, 1.50])
    ax_b.plot(eps_op, al_op, color="#000000", ls="-", lw=1.35, zorder=6)
    ax_b.plot([0.01, 0.10], [1.50, 1.50], "o", color="#FFFFFF", mec="#000000", mew=0.95, ms=4.2, zorder=7)
    ax_b.plot([0.05], [1.50], marker="D", color="#0072B2", mec="#000000", mew=0.80, ms=5.0, zorder=8)

    ax_b.set_xscale("log")
    ax_b.set_xlim(0.005, 0.20)
    ax_b.set_ylim(1.15, 1.95)
    ax_b.set_yticks([1.2, 1.4, 1.6, 1.8])
    ax_b.xaxis.set_major_locator(mticker.FixedLocator([0.005, 0.01, 0.02, 0.05, 0.10, 0.20]))
    ax_b.xaxis.set_major_formatter(mticker.FixedFormatter(["0.005", "0.01", "0.02", "0.05", "0.1", "0.2"]))
    ax_b.xaxis.set_minor_locator(mticker.NullLocator())
    ax_b.set_xlabel(r"Small-jump cutoff $\varepsilon$")
    ax_b.set_ylabel(r"Stability index $\alpha$")
    ax_b.set_title("Small-jump $(\\varepsilon,\\alpha)$ bias\u2013stiffness diagram", pad=5, color=pal["black"])

    h_b_leg = [
        Line2D([0], [0], color="#1E293B", ls="-", lw=0.85, label=r"Taylor $L^2$ ($\log_{10}$)"),
        Line2D([0], [0], color="#D55E00", ls="--", lw=0.95, label=r"$\Lambda_\varepsilon/\lambda$"),
        Line2D([0], [0], color="#000000", ls="-", lw=1.2, marker="D", mfc="#0072B2", mec="#000000", ms=4.2, label=r"Duffing $\varepsilon^\star=0.05$"),
    ]
    leg_b10 = ax_b.legend(handles=h_b_leg, loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.94, fontsize=4.8, handlelength=1.20, handletextpad=0.30, borderpad=0.14)
    leg_b10.get_frame().set_linewidth(0.45)
    ax_b.text(0.060, 1.40, r"TV $= 0.127$", fontsize=4.9, color="#000000", ha="center", va="top", path_effects=[pe.Stroke(linewidth=1.8, foreground="white"), pe.Normal()])
    fig_utils.add_panel_tag(ax_b, label="(b)", x=-0.20, y=1.12)

    # -------------------------------------------------------------------------
    # Panel (c): Dual Portrait Split — 1D/4D Tail Wings + Unit-Ball Quadrature
    # -------------------------------------------------------------------------
    r_w = f10_cache["r_wing"]
    p4_ex = f10_cache["p_4d_exact_w"]
    p4_st = f10_cache["p_4d_stud_w"]
    p4_ga = f10_cache["p_4d_gauss_w"]
    p1_bx = f10_cache["p_1d_box_w"]

    ax_c1.semilogy(r_w, p4_ga, color="#D55E00", ls="--", lw=1.35, label="4D Gauss", zorder=4)
    mask_box = (r_w <= 4.0) & (p1_bx >= 1e-6)
    ax_c1.semilogy(r_w[mask_box], p1_bx[mask_box], color="#64748B", ls="-.", lw=1.20, label="1D Box", zorder=3)
    if np.any(mask_box):
        ax_c1.semilogy([4.0, 4.0], [float(p1_bx[mask_box][-1]), 1e-6], color="#64748B", ls="-.", lw=1.00, alpha=0.80, zorder=3)
    (l_c4,) = ax_c1.semilogy(r_w, p4_st, color="#0072B2", ls="-", lw=1.95, label="4D Stud-t", zorder=6)
    l_c4.set_path_effects([pe.Stroke(linewidth=2.7, foreground="white"), pe.Normal()])
    ax_c1.semilogy(r_w, p4_ex, color="#000000", ls=":", lw=1.25, label="4D Exact", zorder=8)

    ax_c1.set_xlim(0.0, 7.2)
    ax_c1.set_ylim(1e-6, 2.5)
    ax_c1.set_xticks([0, 2, 4, 6])
    ax_c1.set_yticks([1e-5, 1e-3, 1e-1, 1e0])
    ax_c1.yaxis.set_minor_locator(mticker.NullLocator())
    ax_c1.set_xlabel(r"Radius $r$")
    ax_c1.set_ylabel(r"Normalized wing $\bar{p}(r)/\bar{p}(0)$")
    ax_c1.set_title("Tail priors (1D & 4D)", pad=5, color=pal["black"])
    ax_c1.legend(loc="lower left", frameon=False, fontsize=4.8, handlelength=1.25, handletextpad=0.25, borderpad=0.10)
    fig_utils.add_panel_tag(ax_c1, label="(c)", x=-0.45, y=1.12)

    q_rows = part3_data["quad_rows"]
    nq_arr = np.array([float(r["n_quad"]) for r in q_rows])
    mv_b0 = np.array([float(r["b0_max_mv"]) for r in q_rows])
    mv_b1 = np.array([float(r["b1_max_mv"]) for r in q_rows])
    mv_ge = np.array([float(r["gauss_env_mean_mv"]) for r in q_rows])

    ax_c2.axhline(1e-14, color="#94A3B8", ls=":", lw=0.75, zorder=1)
    (l_q1,) = ax_c2.loglog(nq_arr, mv_b1, ls="-", marker="o", color="#0072B2", lw=1.60, ms=2.8, label=r"Duffing ($\kappa=3.5$)", zorder=6)
    l_q1.set_path_effects([pe.Stroke(linewidth=2.4, foreground="white"), pe.Normal()])
    ax_c2.loglog(nq_arr, mv_b0, ls="--", marker="^", color="#009E73", lw=1.25, ms=2.7, mfc="white", label=r"OU ($\kappa=1.5$)", zorder=5)
    ax_c2.loglog(nq_arr, mv_ge, ls=":", marker="s", color="#57606A", lw=1.20, ms=2.4, mfc="white", label="Gauss env.", zorder=4)
    ax_c2.text(1050.0, 3.0e-10, r"$\mathcal{O}(Q^{-2.7})$", fontsize=5.0, color="#000000", ha="center", va="bottom")
    ax_c2.set_xlim(140.0, 3200.0)
    ax_c2.set_ylim(2e-15, 1.5e-4)
    ax_c2.set_xticks([168, 672, 2688])
    ax_c2.set_xticklabels(["168", "672", "2688"])
    ax_c2.xaxis.set_minor_locator(mticker.NullLocator())
    ax_c2.set_yticks([1e-14, 1e-10, 1e-6])
    ax_c2.yaxis.set_minor_locator(mticker.NullLocator())
    ax_c2.set_xlabel(r"Unit-ball nodes $Q$")
    ax_c2.set_ylabel("Mass viol.", labelpad=1.5)
    ax_c2.set_title("Unit-ball quadrature", pad=5, color=pal["black"])
    ax_c2.text(1150.0, 3.0e-14, r"$10^{-14}$ floor", fontsize=4.6, color="#000000", ha="center", va="bottom")
    ax_c2.legend(loc="upper right", frameon=False, fontsize=4.7, handlelength=1.25, handletextpad=0.22, borderpad=0.10)

    # -------------------------------------------------------------------------
    # Panel (d): Dimensional Trace Scaling + Synchronized Parity Track
    # -------------------------------------------------------------------------
    dims_arr = np.array(a4_data["dims"], dtype=float)
    exact_ms = np.array(a4_data["exact_ms"], dtype=float)
    hutch_ms = np.array(a4_data["hutch_ms"], dtype=float)
    pct_save = 100.0 * (1.0 - float(hutch_ms[-1]) / float(exact_ms[-1]))

    ax_d.plot(dims_arr, exact_ms, ls="-", marker="s", color="#D55E00", lw=1.55, ms=3.8, label=r"Exact Hessian $\mathcal{O}(d)$", zorder=5)
    (l_hu,) = ax_d.plot(dims_arr, hutch_ms, ls="-", marker="o", color="#0072B2", lw=1.80, ms=4.0, label=r"Hutchinson ($R=2$) $\mathcal{O}(1)$", zorder=7)
    l_hu.set_path_effects([pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()])
    fig_utils.add_double_arrow_bracket(
        ax_d, (6.0, float(hutch_ms[-1]) + 12.0), (6.0, float(exact_ms[-1]) - 12.0),
        text=rf"$-{pct_save:.0f}\%$ ($d=6$)", text_pos=(5.82, 0.5 * (float(hutch_ms[-1]) + float(exact_ms[-1]))),
        fontsize=5.2, bold=False, ha="right", va="center",
    )
    ax_d.set_xlim(0.75, 6.25)
    ax_d.set_ylim(100, 680)
    ax_d.set_yticks([150, 350, 550])
    ax_d.set_ylabel("Step Latency (ms)")
    ax_d.set_title("Dimensional trace scaling & 4D parity", pad=5, color=pal["black"])
    ax_d.tick_params(labelbottom=False)
    ax_d.legend(loc="upper left", frameon=False, fontsize=5.2, labelcolor=pal["black"])
    fig_utils.add_panel_tag(ax_d, label="(d)", x=-0.20, y=1.18)

    exact_tv = np.array(a4_data["exact_tv"], dtype=float)
    hutch_tv = np.array(a4_data["hutch_tv"], dtype=float)
    twin_tv = float(jcp_add_data["ablation_4d_trace_and_twin"]["twin_debiased_r1_1"]["proj_tv"])
    ax_d_sub.plot(dims_arr, exact_tv, ls="-", marker="s", color="#D55E00", lw=1.25, ms=3.2, zorder=4)
    (l_ht,) = ax_d_sub.plot(dims_arr, hutch_tv, ls="-", marker="o", color="#0072B2", lw=1.55, ms=3.4, zorder=6)
    l_ht.set_path_effects([pe.Stroke(linewidth=2.4, foreground="white"), pe.Normal()])
    ax_d_sub.plot([4.0], [twin_tv], "*", color="#E69F00", mec="#000000", mew=0.5, ms=7.2, zorder=9)
    ax_d_sub.text(3.75, twin_tv, f"Twin ({twin_tv:.3f})", fontsize=5.0, color="#000000", ha="right", va="center")
    ax_d_sub.set_xticks(dims_arr)
    ax_d_sub.set_ylim(0.001, 0.048)
    ax_d_sub.set_yticks([0.01, 0.03])
    ax_d_sub.set_xlabel(r"State dimension $d$")
    ax_d_sub.set_ylabel(r"Proj. TV $\downarrow$")

    pub_style.save_pub_figure(fig, str(out_dir / "fig10_ablation_studies"))
    plt.close(fig)

    print("\n=== Ablations Summary Complete ===")
    print(f"A1 Loss TailRelL2: Gauge-Log={a1_gauge_agg['tail_rel_l2']:.3f} vs Uncentered={uncentered_agg['tail_rel_l2']:.3f} vs Direct={direct_agg['tail_rel_l2']:.3f}")
    print(f"A2 Quad TV: MIS(0.05)={a2_mis_agg['tv_dist']:.4f} vs Anti={anti_agg['tv_dist']:.4f} vs Naive={naive_agg['tv_dist']:.4f} | eps=0.01:{eps01_agg['tv_dist']:.4f} eps=0.10:{eps10_agg['tv_dist']:.4f}")
    print(f"A4 Scaling ms/step: exact={a4_data['exact_ms']} vs hutch={a4_data['hutch_ms']}")


if __name__ == "__main__":
    main()
