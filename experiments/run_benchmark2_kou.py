"""Milestone 2B: Benchmark 2 — Parametric 1D Asymmetric Kou Double-Exponential Jump-Diffusion PIDE."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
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
from experiments.train_utils import compute_rank_thresholds, eval_gmm_1d_torch, format_ranked_cell, predict_on_grid  # noqa: E402
from src.baselines import (  # noqa: E402
    AdaptiveStudentTFlowOperator,
    CauchyBaseFlowOperator,
    GMDOperator,
    GaussianBaseFlowOperator,
    LevyScorePINNOperator,
    SMMOperator,
)
from src.kou_quadrature import (  # noqa: E402
    AsymmetricKouGibbsDeepONet,
    KOU_PARAM_CENTER,
    KOU_PARAM_SCALE,
    KouOperatorInputs,
    analytical_kou_ou_pdf,
    compute_kou_log_pide_residual,
    compute_kou_soft_penalty_loss,
    simulate_kou_ou_sde_mc,
)
from src.losses import compute_ic_loss_gibbs  # noqa: E402
from src.metrics import compute_all_metrics  # noqa: E402
from src.models import BoxTruncatedGibbsDeepONet, SoftPenaltyPIDeepONet  # noqa: E402
from src.utils import gauss_legendre_1d, resolve_device, set_seed  # noqa: E402


TEST_CASES = [
    {"name": "KouA_RightSkew", "a": -1.0, "D": 0.12, "lam": 0.85, "p_up": 0.78, "eta_plus": 2.2, "eta_minus": 4.2, "m0": 0.0, "s0": 0.55},
    {"name": "KouB_CrashLeftSkew", "a": -0.9, "D": 0.12, "lam": 0.85, "p_up": 0.22, "eta_plus": 4.2, "eta_minus": 2.1, "m0": 0.0, "s0": 0.55},
    {"name": "KouC_SymHeavy", "a": -1.1, "D": 0.15, "lam": 0.70, "p_up": 0.50, "eta_plus": 2.4, "eta_minus": 2.4, "m0": 0.0, "s0": 0.60},
    {"name": "KouD_ShiftedAsym", "a": -0.8, "D": 0.18, "lam": 0.65, "p_up": 0.70, "eta_plus": 2.5, "eta_minus": 3.8, "m0": -0.5, "s0": 0.50},
    {"name": "KouE_PureGaussLimit", "a": -1.0, "D": 0.22, "lam": 0.0, "p_up": 0.50, "eta_plus": 3.0, "eta_minus": 3.0, "m0": 0.3, "s0": 0.60},
]


def _make_kou_test_phi(case: dict[str, float], num_sensors: int, sensor_hw: float, device: torch.device) -> KouOperatorInputs:
    xs = torch.linspace(-sensor_hw, sensor_hw, num_sensors, device=device)
    p0 = torch.exp(-0.5 * ((xs - case["m0"]) / case["s0"]) ** 2) / (math.sqrt(2.0 * math.pi) * case["s0"])
    params = torch.tensor(
        [[case["a"], case["D"], case["lam"], case["p_up"], case["eta_plus"], case["eta_minus"]]],
        dtype=torch.float32,
        device=device,
    )
    return KouOperatorInputs(p0_sensors=p0.unsqueeze(0), params=params)


def _sample_kou_batch(
    batch_size: int,
    sensor_x: torch.Tensor,
    ic_x_nodes: torch.Tensor,
    param_ranges: dict[str, tuple[float, float]],
    device: torch.device,
) -> tuple[KouOperatorInputs, torch.Tensor, torch.Tensor]:
    B = batch_size
    dtype = sensor_x.dtype
    is_bimodal = (torch.rand(B, 1, device=device) < 0.5).to(dtype)
    w1 = torch.where(is_bimodal > 0.5, 0.3 + 0.4 * torch.rand(B, 1, device=device, dtype=dtype), torch.ones(B, 1, device=device, dtype=dtype))
    m1 = -0.8 + 1.6 * torch.rand(B, 1, device=device, dtype=dtype)
    s1 = 0.45 + 0.35 * torch.rand(B, 1, device=device, dtype=dtype)
    m2 = -0.8 + 1.6 * torch.rand(B, 1, device=device, dtype=dtype)
    s2 = 0.45 + 0.35 * torch.rand(B, 1, device=device, dtype=dtype)

    p0_sensors = eval_gmm_1d_torch(sensor_x.view(1, -1), w1, m1, s1, m2, s2)
    p0_ic = eval_gmm_1d_torch(ic_x_nodes.view(1, -1), w1, m1, s1, m2, s2).unsqueeze(-1)
    lp0_ic = torch.log(p0_ic.clamp_min(1e-25))

    def _u(key: str) -> torch.Tensor:
        lo, hi = param_ranges[key]
        return lo + (hi - lo) * torch.rand(B, device=device, dtype=dtype)

    a = _u("a")
    D = _u("D")
    lam = torch.where(torch.rand(B, device=device) < 0.25, torch.zeros(B, device=device, dtype=dtype), _u("lambda_jump"))
    p_up = _u("p_up")
    ep = _u("eta_plus")
    em = _u("eta_minus")
    params = torch.stack([a, D, lam, p_up, ep, em], dim=-1)
    return KouOperatorInputs(p0_sensors=p0_sensors, params=params), p0_ic, lp0_ic


def _train_kou_model(
    model: torch.nn.Module,
    model_name: str,
    param_ranges: dict[str, tuple[float, float]],
    t_max: float,
    epochs: int,
    ic_warmup: int,
    batch_size: int,
    n_t: int,
    n_x: int,
    n_local: int,
    n_bulk: int,
    lr: float,
    lambda_ic: float,
    sensor_hw: float,
    num_sensors: int,
    device: torch.device,
) -> dict[str, float]:
    model = model.to(device)
    sensor_x = torch.linspace(-sensor_hw, sensor_hw, num_sensors, device=device)
    is_box = isinstance(model, BoxTruncatedGibbsDeepONet)
    is_soft = isinstance(model, SoftPenaltyPIDeepONet)
    is_ours = isinstance(model, AsymmetricKouGibbsDeepONet)
    ic_half = 3.8 if is_box else 6.0
    gl_n, gl_w, _, _ = gauss_legendre_1d(96, device=device)
    ic_x_nodes = gl_n * ic_half
    ic_w_nodes = (gl_w * ic_half).view(1, -1, 1)

    t_start = time.perf_counter()
    warm_opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-5)
    warm_sched = torch.optim.lr_scheduler.CosineAnnealingLR(warm_opt, T_max=ic_warmup, eta_min=5e-4)
    for w_step in range(1, ic_warmup + 1):
        model.train()
        warm_opt.zero_grad(set_to_none=True)
        phi_w, p0_w, lp0_w = _sample_kou_batch(16, sensor_x, ic_x_nodes, param_ranges, device)
        x_w = ic_x_nodes.view(1, -1, 1).expand(16, -1, 1)
        if is_soft:
            t0_w = torch.zeros(16, x_w.shape[1], 1, device=device)
            w_loss = (model(x_w, t0_w, phi_w) - p0_w).pow(2).mean()
        else:
            w_loss = compute_ic_loss_gibbs(model, x_w, lp0_w, p0_w, phi_w, ic_w_nodes)
        w_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
        warm_opt.step()
        warm_sched.step()
        if w_step == ic_warmup:
            print(f"[{model_name}] warmup {w_step:4d}/{ic_warmup} | ic_warm={w_loss.item():.4f} | {time.perf_counter()-t_start:.1f}s", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    use_ema = not is_soft
    ema_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        phi, p0_ic, lp0_ic = _sample_kou_batch(batch_size, sensor_x, ic_x_nodes, param_ranges, device)
        t_strata = (torch.arange(n_t, device=device).view(1, n_t, 1) + torch.rand(batch_size, n_t, 1, device=device)) / float(n_t)
        t_col = (0.01 + (t_max - 0.01) * (t_strata ** 1.15)).requires_grad_(True)

        if is_ours:
            with torch.no_grad():
                b_col = model.encode_branch(phi)
                _, cp_col = model.compute_log_z_and_weights(t_col.detach(), phi, b_vec=b_col)
                _, _, _, ep_c, em_c, mu_col = model._envelope_params(b_col, t_col.detach(), phi)
                x_bulk_full, _, _ = model.sample_bulk_proposal(cp_col, n_x, mu=mu_col)
                x_bulk_full = x_bulk_full.clamp(-10.0, 10.0)

                mu_exp = mu_col.view(batch_size, n_t, 1, 1)
                ep_exp = ep_c.view(batch_size, 1, 1, 1)
                em_exp = em_c.view(batch_size, 1, 1, 1)
                has_jump = (phi.lambda_jump > 1e-4).view(batch_size, 1, 1, 1)

                # Jump rows: 72% bulk + 28% directional eta-scaled asymmetric tails
                n_bj = max(1, int(round(0.72 * n_x)))
                n_tj = max(2, n_x - n_bj)
                n_r = n_tj // 2
                n_l = n_tj - n_r
                sr = (torch.arange(n_r, device=device).view(1, 1, n_r, 1) + torch.rand(batch_size, n_t, n_r, 1, device=device)) / float(n_r)
                sl = (torch.arange(n_l, device=device).view(1, 1, n_l, 1) + torch.rand(batch_size, n_t, n_l, 1, device=device)) / float(n_l)
                x_r = (mu_exp + (1.8 + 9.5 * sr) / ep_exp).clamp(-10.0, 10.0)
                x_l = (mu_exp - (1.8 + 9.5 * sl) / em_exp).clamp(-10.0, 10.0)
                x_jump = torch.cat([x_bulk_full[:, :, :n_bj, :], x_r, x_l], dim=2)[:, :, :n_x, :]

                # Pure diffusion rows: 75% bulk + 25% flank
                n_bg = max(1, int(round(0.75 * n_x)))
                n_fg = max(0, n_x - n_bg)
                if n_fg > 0:
                    fs = torch.where(torch.rand(batch_size, n_t, n_fg, 1, device=device) < 0.5, -1.0, 1.0)
                    ff = (torch.arange(n_fg, device=device).view(1, 1, n_fg, 1) + torch.rand(batch_size, n_t, n_fg, 1, device=device)) / float(n_fg)
                    x_diff = torch.cat([x_bulk_full[:, :, :n_bg, :], mu_exp + fs * (1.4 + 1.8 * ff)], dim=2)
                else:
                    x_diff = x_bulk_full
                x_col = torch.where(has_jump, x_jump, x_diff)
            x_col = x_col.detach().requires_grad_(True)
        elif isinstance(model, (SMMOperator, CauchyBaseFlowOperator, AdaptiveStudentTFlowOperator, LevyScorePINNOperator)):
            with torch.no_grad():
                b_col = model.encode_branch(phi)
                _, cp_col = model.compute_log_z_and_weights(t_col.detach(), phi, b_vec=b_col)
                n_bc = max(1, int(round(0.65 * n_x)))
                xb, _, _ = model.sample_bulk_proposal(cp_col, n_bc)
                xb = xb.clamp(-9.0, 9.0)
                n_tc = max(0, n_x - n_bc)
                if n_tc > 0:
                    n_tr = n_tc // 2
                    n_tl = n_tc - n_tr
                    sr = (torch.arange(n_tr, device=device).view(1, 1, n_tr, 1) + torch.rand(batch_size, n_t, n_tr, 1, device=device)) / float(max(1, n_tr))
                    sl = (torch.arange(n_tl, device=device).view(1, 1, n_tl, 1) + torch.rand(batch_size, n_t, n_tl, 1, device=device)) / float(max(1, n_tl))
                    x_col = torch.cat([xb, 1.5 + 8.0 * sr, -(1.5 + 8.0 * sl)], dim=2)
                else:
                    x_col = xb
            x_col = x_col.detach().requires_grad_(True)
        elif isinstance(model, (GMDOperator, GaussianBaseFlowOperator)):
            with torch.no_grad():
                b_col = model.encode_branch(phi)
                _, cp_col = model.compute_log_z_and_weights(t_col.detach(), phi, b_vec=b_col)
                n_bc = max(1, int(round(0.80 * n_x)))
                xb, _, _ = model.sample_bulk_proposal(cp_col, n_bc)
                xb = xb.clamp(-4.5, 4.5)
                if n_x > n_bc:
                    xu = -3.5 + 7.0 * torch.rand(batch_size, n_t, n_x - n_bc, 1, device=device)
                    x_col = torch.cat([xb, xu], dim=2)
                else:
                    x_col = xb
            x_col = x_col.detach().requires_grad_(True)
        elif is_box:
            x_col = (-3.95 + 7.90 * torch.rand(batch_size, n_t, n_x, 1, device=device)).requires_grad_(True)
        else:
            n_core = max(1, int(round(0.65 * n_x)))
            x_core = -4.0 + 8.0 * torch.rand(batch_size, n_t, n_core, 1, device=device)
            x_outer = -10.0 + 20.0 * torch.rand(batch_size, n_t, max(0, n_x - n_core), 1, device=device)
            x_col = torch.cat([x_core, x_outer], dim=2).requires_grad_(True)

        if is_soft:
            loss, loss_dict = compute_kou_soft_penalty_loss(
                model=model,
                x=x_col,
                t_slice=t_col,
                phi=phi,
                x_ic=ic_x_nodes.view(1, -1, 1).expand(batch_size, -1, 1),
                p0_ic=p0_ic,
                n_local=n_local,
                mass_domain=12.0,
                lambda_ic=lambda_ic,
                lambda_pos=15.0,
                lambda_mass=15.0,
            )
            pde_val, ic_val = float(loss_dict["loss_pde"].item()), float(loss_dict["loss_ic"].item())
        else:
            x_det = x_col.detach()
            scale_w = 1.0 / (1.0 + 0.08 * (x_det ** 2))
            if is_ours:
                _, aux = compute_kou_log_pide_residual(
                    model=model,
                    x=x_col,
                    t_slice=t_col,
                    phi=phi,
                    n_local=max(n_local, 24),
                    n_bulk=max(n_bulk, 48),
                    omega=0.5,
                    gauge_centering=True,
                    return_twin=True,
                )
                r1_s = 6.0 * torch.tanh((aux["res_1"] * scale_w) / 6.0)
                r2_s = 6.0 * torch.tanh((aux["res_2"] * scale_w) / 6.0)
                loss_pde = 0.5 * (r1_s * r2_s).mean()
            else:
                res, _ = compute_kou_log_pide_residual(
                    model=model,
                    x=x_col,
                    t_slice=t_col,
                    phi=phi,
                    n_local=n_local,
                    n_bulk=n_bulk,
                    omega=0.5,
                    gauge_centering=True,
                )
                loss_pde = F.huber_loss(res * scale_w, torch.zeros_like(res), delta=4.0)
            loss_ic = compute_ic_loss_gibbs(model, ic_x_nodes.view(1, -1, 1).expand(batch_size, -1, 1), lp0_ic, p0_ic, phi, ic_w_nodes)
            lambda_ic_eff = 25.0 if is_ours else lambda_ic
            loss = loss_pde + lambda_ic_eff * loss_ic
            pde_val, ic_val = float(loss_pde.item()), float(loss_ic.item())

        if (not is_soft) and (not math.isfinite(loss.item()) or pde_val > 5000.0):
            opt.zero_grad(set_to_none=True)
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0 if (not is_soft) else 5.0)
        opt.step()
        sched.step()

        if use_ema and epoch >= max(1, epochs // 3):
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

        if epoch == 10 or epoch % max(1, epochs // 6) == 0 or epoch == epochs:
            print(
                f"[{model_name}] epoch {epoch:4d}/{epochs} | total={loss.item():.4f} "
                f"pde={pde_val:.4f} ic={ic_val:.4f} | {time.perf_counter()-t_start:.1f}s",
                flush=True,
            )

    if use_ema and ema_state is not None:
        model.load_state_dict(ema_state)
    return {"train_time_s": time.perf_counter() - t_start}


def _compute_asym_slope_err(
    x_grid: np.ndarray,
    p_pred: np.ndarray,
    p_true: np.ndarray,
    eta_plus: float,
    eta_minus: float,
) -> float:
    mask_pos = (x_grid >= 1.8) & (p_true >= 1e-6) & (p_true <= 1e-2) & (p_pred > 1e-12)
    mask_neg = (x_grid <= -1.8) & (p_true >= 1e-6) & (p_true <= 1e-2) & (p_pred > 1e-12)
    if np.sum(mask_pos) < 8 or np.sum(mask_neg) < 8:
        return float("nan")
    sp = float(np.polyfit(x_grid[mask_pos], np.log(p_pred[mask_pos]), 1)[0])
    sn = float(np.polyfit(x_grid[mask_neg], np.log(p_pred[mask_neg]), 1)[0])
    return 0.5 * (abs(sp - (-eta_plus)) + abs(sn - eta_minus))


def _write_table3_latex(summary_rows: list[dict], out_path: Path) -> None:
    metric_specs = [
        ("mass_violation", lambda v: f"{v:.2e}"),
        ("negativity_rate", lambda v: f"{100 * v:.2f}"),
        ("tv_dist", lambda v: f"{v:.4f}"),
        ("kl_div", lambda v: f"{v:.4f}"),
        ("wasserstein_1", lambda v: f"{v:.4f}"),
        ("tail_rel_l2", lambda v: f"{v:.3f}"),
        ("asym_slope_err", lambda v: f"{v:.3f}"),
    ]
    ranks = compute_rank_thresholds(summary_rows, metric_specs)

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{\textbf{Benchmark 2 summary on Parametric 1D Asymmetric Kou Jump-Diffusion PIDE across 5 test scenarios.} Best result per column in \textbf{bold}, second best \underline{underlined} when unique. Our \texttt{SP-Levy-DeepONet} matches both unequal exponential tails ($-\eta_+$ right, $+\eta_-$ left) simultaneously while preserving exact positivity and unit mass.}",
        r"\label{tab:benchmark2_kou}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\relax Method & Mass Viol. $\downarrow$ & Neg. (\%) $\downarrow$ & TV $\downarrow$ & KL $\downarrow$ & $W_1$ $\downarrow$ & Tail Rel-$L^2$ $\downarrow$ & Asym. Slope Err. $\downarrow$ \\",
        r"\midrule",
    ]
    for r in summary_rows:
        is_ours = r["model"] == "SP-Levy-DeepONet"
        prefix = r"\rowcolor{gray!10} " if is_ours else r"\relax "
        cells = [format_ranked_cell(float(r[k]), k, fn, ranks) for k, fn in metric_specs]
        lines.append(f"{prefix}{r['model']} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    lines.append(r"\relax Score-fPINN & \multicolumn{7}{c}{\textit{N/A --- restricted to symmetric Riesz fractional Laplacian}} \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=350)
    parser.add_argument("--ic-warmup", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--n-t", type=int, default=5)
    parser.add_argument("--n-x", type=int, default=32)
    parser.add_argument("--n-local", type=int, default=12)
    parser.add_argument("--n-bulk", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse-baselines", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--retrain-only", type=str, default="")
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device("cuda")
    out_dir = ROOT / "results" / "milestone2"
    out_dir.mkdir(parents=True, exist_ok=True)

    param_ranges = {
        "a": (-1.5, -0.6),
        "D": (0.08, 0.30),
        "lambda_jump": (0.0, 1.0),
        "p_up": (0.20, 0.80),
        "eta_plus": (2.0, 4.5),
        "eta_minus": (2.0, 4.5),
    }
    t_max = 1.5
    num_sensors, sensor_hw = 64, 5.0
    common_kw = dict(num_sensors=num_sensors, branch_hidden_dims=[80, 80], trunk_hidden_dims=[80, 80], latent_dim=48, t_max=t_max)

    models = {
        "SP-Levy-DeepONet": AsymmetricKouGibbsDeepONet(**common_kw, fourier_features=16, ell=2.0, n_quadrature=128),
        "Levy-Score-Operator": LevyScorePINNOperator(**common_kw, num_params=6, fourier_features=16, ell=2.0, n_quadrature=128, param_center=KOU_PARAM_CENTER, param_scale=KOU_PARAM_SCALE),
        "Adaptive-t-Flow": AdaptiveStudentTFlowOperator(**common_kw, num_params=6, n_radial=8, param_center=KOU_PARAM_CENTER, param_scale=KOU_PARAM_SCALE),
        "SMM-Operator": SMMOperator(**common_kw, num_params=6, n_components=12, param_center=KOU_PARAM_CENTER, param_scale=KOU_PARAM_SCALE),
        "Fractional-KRnet": CauchyBaseFlowOperator(**common_kw, num_params=6, n_radial=8, param_center=KOU_PARAM_CENTER, param_scale=KOU_PARAM_SCALE),
        "PAPS-GMD": GMDOperator(**common_kw, num_params=6, n_components=12, param_center=KOU_PARAM_CENTER, param_scale=KOU_PARAM_SCALE),
        "Transition-CNF": GaussianBaseFlowOperator(**common_kw, num_params=6, n_radial=8, param_center=KOU_PARAM_CENTER, param_scale=KOU_PARAM_SCALE),
        "Box-Truncated-Log": BoxTruncatedGibbsDeepONet(**common_kw, fourier_features=16, box_half_width=4.0, n_quadrature=128, num_params=6, param_center=KOU_PARAM_CENTER, param_scale=KOU_PARAM_SCALE),
        "Soft-Penalty-DeepONet": SoftPenaltyPIDeepONet(**common_kw, fourier_features=16, coord_scale=4.0, num_params=6, param_center=KOU_PARAM_CENTER, param_scale=KOU_PARAM_SCALE),
    }

    prev_times: dict[str, float] = {}
    summary_path = out_dir / "benchmark2_kou_summary.json"
    if (args.plot_only or args.reuse_baselines or args.eval_only or args.retrain_only) and summary_path.exists():
        prev_json = json.loads(summary_path.read_text(encoding="utf-8"))
        prev_times = {r["model"]: float(r["train_time_s"]) for r in prev_json.get("summary", [])}

    train_stats: dict[str, dict[str, float]] = {}
    retrain_set = {s.strip() for s in args.retrain_only.split(",") if s.strip()}
    for name, mdl in models.items():
        if args.plot_only and name == "Soft-Penalty-DeepONet":
            continue
        ckpt_path = out_dir / f"b2_{name.lower().replace('-', '_')}.pt"
        should_load = (
            args.plot_only
            or args.eval_only
            or (bool(retrain_set) and name not in retrain_set)
            or (args.reuse_baselines and name != "SP-Levy-DeepONet")
        )
        if should_load and ckpt_path.exists() and name in prev_times:
            mdl.to(device)
            mdl.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
            mdl.eval()
            train_stats[name] = {"train_time_s": prev_times[name]}
            print(f"[B2/{name}] loaded saved baseline checkpoint ({ckpt_path.name})", flush=True)
            continue
        set_seed(args.seed)
        train_stats[name] = _train_kou_model(
            model=mdl,
            model_name=f"B2/{name}",
            param_ranges=param_ranges,
            t_max=t_max,
            epochs=args.epochs,
            ic_warmup=args.ic_warmup,
            batch_size=args.batch_size,
            n_t=args.n_t,
            n_x=args.n_x,
            n_local=args.n_local,
            n_bulk=args.n_bulk,
            lr=1.5e-3,
            lambda_ic=20.0,
            sensor_hw=sensor_hw,
            num_sensors=num_sensors,
            device=device,
        )
        torch.save(mdl.state_dict(), ckpt_path)

    x_eval = np.linspace(-10.0, 10.0, 801)
    t_evals = [1.5] if args.plot_only else [0.5, 1.0, 1.5]
    cases_for_ref = TEST_CASES[:4] if args.plot_only else TEST_CASES
    fig6_cache_path = ROOT / "results" / "revision" / "_plot_cache" / "fig6_kou_cache.npz"
    fig6_cache_path.parent.mkdir(parents=True, exist_ok=True)
    kou_st_loaded = False
    matched_ckpt = ROOT / "results" / "revision" / "b2_sp_levy_deeponet_matched_single.pt"
    slope_models = [
        "SP-Levy-DeepONet",
        "SP-Levy-Matched-1Rep",
        "Levy-Score-Operator",
        "Adaptive-t-Flow",
        "SMM-Operator",
        "Fractional-KRnet",
    ]
    slope_cache: dict[str, np.ndarray] = {}

    def _fit_wing_rates(p_pred: np.ndarray, p_true: np.ndarray) -> tuple[float, float]:
        mp = (x_eval >= 1.8) & (p_true >= 1e-6) & (p_true <= 1e-2) & (p_pred > 1e-12)
        mn = (x_eval <= -1.8) & (p_true >= 1e-6) & (p_true <= 1e-2) & (p_pred > 1e-12)
        ep_hat = float(-np.polyfit(x_eval[mp], np.log(p_pred[mp]), 1)[0]) if np.sum(mp) >= 8 else float("nan")
        em_hat = float(np.polyfit(x_eval[mn], np.log(p_pred[mn]), 1)[0]) if np.sum(mn) >= 8 else float("nan")
        return ep_hat, em_hat

    if args.plot_only and fig6_cache_path.exists():
        lc6 = np.load(fig6_cache_path)
        ref_cache = {
            c["name"]: {1.5: lc6[f"{c['name']}_1.5"]}
            for c in cases_for_ref if f"{c['name']}_1.5" in lc6
        }
        if (
            int(lc6.get("schema_version", 0)) == 3
            and "p_kou_sp_st" in lc6
            and "p_kou_ref_st" in lc6
            and "eta_hat_SP-Levy-Matched-1Rep" in lc6
            and len(ref_cache) == len(cases_for_ref)
        ):
            t_kou_st = lc6["t_kou_st"]
            x_kou_st = lc6["x_kou_st"]
            p_kou_sp_st = lc6["p_kou_sp_st"]
            p_kou_ref_st = lc6["p_kou_ref_st"]
            for sm in slope_models:
                slope_cache[sm] = lc6[f"eta_hat_{sm}"]
            kou_st_loaded = True

    if not kou_st_loaded:
        ref_cache = {
            c["name"]: {
                tv: analytical_kou_ou_pdf(x_eval, tv, c["a"], c["D"], c["lam"], c["p_up"], c["eta_plus"], c["eta_minus"], c["m0"], c["s0"])
                for tv in t_evals
            }
            for c in cases_for_ref
        }
        ca_st = TEST_CASES[0]
        phi_st_k = _make_kou_test_phi(ca_st, num_sensors, sensor_hw, device)
        t_kou_st = np.linspace(0.06, 1.5, 36)
        x_kou_st = np.linspace(-3.8, 5.8, 221)
        p_kou_ref_st = np.stack(
            [analytical_kou_ou_pdf(x_kou_st, float(tv), ca_st["a"], ca_st["D"], ca_st["lam"], ca_st["p_up"], ca_st["eta_plus"], ca_st["eta_minus"], ca_st["m0"], ca_st["s0"]) for tv in t_kou_st],
            axis=0,
        )
        p_kou_sp_st = np.stack(
            [predict_on_grid(models["SP-Levy-DeepONet"], phi_st_k, x_kou_st, float(tv), device=device)[0] for tv in t_kou_st],
            axis=0,
        )
        mdl_matched = AsymmetricKouGibbsDeepONet(**common_kw, fourier_features=16, ell=2.0, n_quadrature=128).to(device)
        mdl_matched.load_state_dict(torch.load(matched_ckpt, map_location=device, weights_only=True))
        mdl_matched.eval()
        eval_pool = {**models, "SP-Levy-Matched-1Rep": mdl_matched}
        for sm in slope_models:
            arr_s = np.zeros((4, 2), dtype=np.float64)
            for ci, cc in enumerate(TEST_CASES[:4]):
                phi_c = _make_kou_test_phi(cc, num_sensors, sensor_hw, device)
                pr_c, _ = predict_on_grid(eval_pool[sm], phi_c, x_eval, 1.5, device=device)
                arr_s[ci, 0], arr_s[ci, 1] = _fit_wing_rates(pr_c, ref_cache[cc["name"]][1.5])
            slope_cache[sm] = arr_s

        save_k = {f"{c['name']}_1.5": ref_cache[c["name"]][1.5] for c in cases_for_ref}
        for sm in slope_models:
            save_k[f"eta_hat_{sm}"] = slope_cache[sm]
        save_k.update({
            "schema_version": np.array(3),
            "t_kou_st": t_kou_st,
            "x_kou_st": x_kou_st,
            "p_kou_sp_st": p_kou_sp_st,
            "p_kou_ref_st": p_kou_ref_st,
        })
        np.savez_compressed(fig6_cache_path, **save_k)

    summary_rows: list[dict[str, float | str]] = []
    if not args.plot_only:
        all_rows: list[dict[str, float | str]] = []
        for name, mdl in models.items():
            m_rows = []
            for c in TEST_CASES:
                phi = _make_kou_test_phi(c, num_sensors, sensor_hw, device)
                for tv in t_evals:
                    p_true = ref_cache[c["name"]][tv]
                    p_pred, mass_w = predict_on_grid(mdl, phi, x_eval, tv, device=device)
                    m = compute_all_metrics(x_eval, p_pred, p_true, kappa_true=None, tail_range=(1e-6, 1e-2), whole_space_mass=mass_w)
                    if c["lam"] > 0.0:
                        m["asym_slope_err"] = _compute_asym_slope_err(x_eval, p_pred, p_true, c["eta_plus"], c["eta_minus"])
                    else:
                        m["asym_slope_err"] = float("nan")
                    all_rows.append({"model": name, "case": c["name"], "t": tv, **m})
                    m_rows.append(m)

            agg: dict[str, float] = {}
            for k in ("mass_violation", "negativity_rate", "kl_div", "tv_dist", "wasserstein_1", "global_rel_l2", "tail_rel_l2", "asym_slope_err"):
                vals = [float(r[k]) for r in m_rows if not math.isnan(float(r[k]))]
                agg[k] = float(np.mean(vals)) if vals else float("nan")
            summary_rows.append({"model": name, "train_time_s": train_stats[name]["train_time_s"], **agg})

        with (out_dir / "benchmark2_kou_metrics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        with (out_dir / "benchmark2_kou_summary.json").open("w", encoding="utf-8") as f:
            json.dump({"args": vars(args), "summary": summary_rows}, f, indent=2)
        _write_table3_latex(summary_rows, out_dir / "table3_benchmark2_kou.tex")

    # Independent 5e5-path exact Kou SDE Monte Carlo overlay on KouA
    case_a = TEST_CASES[0]
    mc_cache = out_dir / f"b2_kouA_mc_n500000_s{args.seed}.npz"
    if mc_cache.exists():
        loaded = np.load(mc_cache)
        mc_c, mc_pdf = loaded["mc_centers"], loaded["pdf_mc"]
    else:
        rng = np.random.default_rng(args.seed)
        x0_mc = rng.normal(case_a["m0"], case_a["s0"], size=500_000)
        x_mc = simulate_kou_ou_sde_mc(
            x0_mc, case_a["a"], case_a["D"], case_a["lam"], case_a["p_up"], case_a["eta_plus"], case_a["eta_minus"], t_final=1.5, seed=args.seed
        )
        edges = np.linspace(-6.0, 6.0, 121)
        mc_c = 0.5 * (edges[:-1] + edges[1:])
        hist, _ = np.histogram(x_mc, bins=edges, density=True)
        mc_pdf = hist * np.mean((x_mc >= -6.0) & (x_mc <= 6.0))
        np.savez(mc_cache, mc_centers=mc_c, pdf_mc=mc_pdf)

    # Plot Figure 6: 2x2 Kou Spatiotemporal Jump Fan, Directional Tails & 4-Scenario Slope Parity
    import matplotlib.ticker as mticker
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    from matplotlib.lines import Line2D

    fig, _dummy_ax, pal = fig_utils.make_paper_figure(
        nrows=1, ncols=1, aspect=0.70, style_fn=pub_style.apply_pub_style
    )
    fig.clf()
    fig.set_layout_engine(None)
    fig.set_size_inches(fig_utils.PAPER_WIDTH_IN, fig_utils.PAPER_WIDTH_IN * 0.70)

    gs_outer = GridSpec(2, 2, figure=fig, left=0.082, right=0.985, top=0.870, bottom=0.092, wspace=0.28, hspace=0.34)

    def _make_split_cell(cell_spec, hr: tuple[float, float] = (1.95, 1.00)):
        gs_c = GridSpecFromSubplotSpec(2, 1, subplot_spec=cell_spec, height_ratios=list(hr), hspace=0.10)
        at = fig.add_subplot(gs_c[0])
        ab = fig.add_subplot(gs_c[1], sharex=at)
        at.tick_params(labelbottom=False, colors="#000000", labelsize=6.6)
        ab.tick_params(colors="#000000", labelsize=6.6)
        for ax_c in (at, ab):
            ax_c.xaxis.label.set_size(7.5)
            ax_c.yaxis.label.set_size(7.5)
            ax_c.title.set_size(7.9)
            ax_c.title.set_color("#000000")
        return at, ab

    ax_a, ax_a_r = _make_split_cell(gs_outer[0, 0], hr=(1.85, 1.00))
    ax_b, ax_b_r = _make_split_cell(gs_outer[0, 1], hr=(1.95, 1.00))
    ax_c, ax_c_r = _make_split_cell(gs_outer[1, 0], hr=(1.95, 1.00))
    ax_d = fig.add_subplot(gs_outer[1, 1])
    ax_d.tick_params(colors="#000000", labelsize=6.6)
    ax_d.xaxis.label.set_size(7.5)
    ax_d.yaxis.label.set_size(7.5)
    ax_d.title.set_size(7.9)
    ax_d.title.set_color("#000000")

    plot_names = [
        "SP-Levy-DeepONet",
        "Levy-Score-Operator",
        "Adaptive-t-Flow",
        "SMM-Operator",
        "Fractional-KRnet",
        "PAPS-GMD",
        "Transition-CNF",
        "Box-Truncated-Log",
    ]
    phi_a = _make_kou_test_phi(case_a, num_sensors, sensor_hw, device)
    case_b = TEST_CASES[1]
    phi_b = _make_kou_test_phi(case_b, num_sensors, sensor_hw, device)

    ref_a = ref_cache[case_a["name"]][1.5]
    ref_b = ref_cache[case_b["name"]][1.5]
    preds_a = {m_name: predict_on_grid(models[m_name], phi_a, x_eval, 1.5, device=device)[0] for m_name in plot_names}
    preds_b = {m_name: predict_on_grid(models[m_name], phi_b, x_eval, 1.5, device=device)[0] for m_name in plot_names}

    # --- Panel (a): 2D Spatiotemporal Skewed Jump-Fan Portrait + Core Density Slice ---
    log_kou_sp = np.log10(np.maximum(p_kou_sp_st, 1e-6))
    log_kou_ref = np.log10(np.maximum(p_kou_ref_st, 1e-6))
    k_levels = np.linspace(-4.2, 0.05, 17)
    cf_kou = ax_a.contourf(
        x_kou_st, t_kou_st, np.clip(log_kou_sp, -4.2, 0.05),
        levels=k_levels, cmap="YlGnBu_r", extend="both", alpha=0.88, zorder=0,
    )
    cs_kou = ax_a.contour(
        x_kou_st, t_kou_st, log_kou_ref,
        levels=[-3.2, -2.0, -0.8], colors="#000000", linestyles="--", linewidths=0.85, zorder=3,
    )
    import matplotlib.patheffects as pe

    txt_kou = ax_a.clabel(
        cs_kou,
        fmt={-3.2: "-3.2", -2.0: "-2.0", -0.8: "-0.8"},
        fontsize=5.0,
        colors="#000000",
        inline_spacing=1.5,
        manual=[(-1.44, 1.24), (3.25, 0.92), (1.85, 0.35), (0.85, 0.55)],
    )
    fig_utils.upright_clabels(txt_kou)
    for t_c in txt_kou:
        t_c.set_rotation(0.0)
        t_c.set_path_effects([pe.Stroke(linewidth=1.8, foreground="white"), pe.Normal()])
    fig_utils.add_inset_colorbar(
        fig,
        ax_a,
        cf_kou,
        bounds=(0.64, 0.85, 0.31, 0.042),
        bg_bounds=(0.60, 0.78, 0.37, 0.20),
        ticks=[-4.0, -2.0, 0.0],
        tick_labels=["-4", "-2", "0"],
        title=r"$\log_{10}\hat{p}$",
        fontsize=4.8,
    )
    ax_a.axvline(4.0, color="#64748B", ls="--", lw=0.70, alpha=0.75, zorder=2)
    ax_a.set_xlim(-3.6, 5.6)
    ax_a.set_ylim(0.06, 1.5)
    ax_a.set_yticks([0.2, 0.6, 1.0, 1.4])
    ax_a.set_ylabel(r"Time $t$")
    ax_a.set_title(r"Jump fan $\log_{10} p$ ($p_{\mathrm{up}}=0.78$)", pad=5, color=pal["black"])
    fig_utils.add_callout(
        ax_a, "Upward\njump fan", xy=(2.35, 0.82), xytext=(3.75, 0.30),
        arrow=True, fontsize=5.1, bold=False, ha="center", rad=-0.08,
    )
    fig_utils.add_callout(
        ax_a, "Steep\ncrash", xy=(-1.55, 0.62), xytext=(-2.65, 1.24),
        arrow=True, fontsize=5.1, bold=False, ha="center", rad=0.06,
    )
    fig_utils.add_panel_tag(ax_a, label="(a)", x=-0.16, y=1.13)

    ax_a_r.axvline(4.0, color="#64748B", ls="--", lw=0.70, alpha=0.65, zorder=1)
    fig_utils.plot_method_curve(ax_a_r, x_eval, ref_a, "Reference", label="Fourier Ref", scale="linear")
    fig_utils.plot_mc_markers(ax_a_r, mc_c, mc_pdf, label="Kou MC", step=4, scale="linear", ms=2.4)
    for m_name in plot_names:
        fig_utils.plot_method_curve(ax_a_r, x_eval, preds_a[m_name], m_name, label=m_name, scale="linear")
    ax_a_r.set_ylim(-0.04, 1.22)
    ax_a_r.set_yticks([0.0, 0.5, 1.0])
    ax_a_r.set_xticks([-2, 0, 2, 4])
    ax_a_r.set_xlabel(r"State $x$ ($t=1.5$ slice)")
    ax_a_r.set_ylabel(r"$p(x, 1.5)$")

    def _local_exp_rate(p_arr: np.ndarray, left_cut: float, right_cut: float) -> np.ndarray:
        lp = np.log(np.maximum(p_arr, 1e-18))
        dlp = np.gradient(lp, x_eval)
        eta = np.where((x_eval <= left_cut) | (x_eval >= right_cut), -np.sign(x_eval) * dlp, np.nan)
        return np.clip(eta, 0.0, 7.5)

    # --- Panel (b): Right-Skewed Tails + Local Directional Decay Rate ---
    fig_utils.shade_tail_band(ax_b, y_low=1e-6, y_high=1e-2)
    fig_utils.mark_box_cutoff(ax_b, x_cut=4.0)
    fig_utils.plot_method_curve(ax_b, x_eval, np.maximum(ref_a, 1e-10), "Reference", scale="semilogy", y_floor=1e-10)
    for m_name in plot_names:
        fig_utils.plot_method_curve(ax_b, x_eval, preds_a[m_name], m_name, scale="semilogy", y_floor=1e-10)
    ax_b.set_xlim(-6.5, 9.0)
    ax_b.set_ylim(2e-7, 2.5)
    ax_b.yaxis.set_major_locator(mticker.FixedLocator([1e-6, 1e-4, 1e-2, 1e0]))
    ax_b.yaxis.set_minor_locator(mticker.NullLocator())
    ax_b.set_ylabel(r"$p(x, 1.5)$ (log)")
    ax_b.set_title(r"Right-skew ($\eta_+=2.2, \eta_-=4.2$)", pad=5, color=pal["black"])
    fig_utils.add_callout(
        ax_b, r"$\propto e^{4.2 x}$", xy=(-1.95, 1.8e-5), xytext=(0.4, 2.8e-5),
        arrow=True, fontsize=5.4, bold=False, ha="left", box_alpha=0.0,
    )
    fig_utils.add_callout(
        ax_b, r"$\propto e^{-2.2 x}$", xy=(4.85, 2.2e-5), xytext=(1.9, 1.3e-6),
        arrow=True, fontsize=5.4, bold=False, ha="center", rad=-0.06, box_alpha=0.0,
    )
    fig_utils.add_panel_tag(ax_b, label="(b)", x=-0.16, y=1.13)

    ax_b_r.plot([-6.5, -1.6], [4.2, 4.2], color="#000000", ls=":", lw=0.85, zorder=2)
    ax_b_r.plot([2.0, 9.0], [2.2, 2.2], color="#000000", ls=":", lw=0.85, zorder=2)
    for m_name in ["Fractional-KRnet", "Adaptive-t-Flow", "Levy-Score-Operator", "SP-Levy-DeepONet"]:
        fig_utils.plot_method_curve(ax_b_r, x_eval, _local_exp_rate(preds_a[m_name], -1.6, 2.0), m_name, scale="linear")
    ax_b_r.set_ylim(0.0, 5.6)
    ax_b_r.set_yticks([1.0, 2.2, 4.2])
    ax_b_r.set_yticklabels(["1.0", "2.2", "4.2"])
    ax_b_r.set_xticks([-5, 0, 5])
    ax_b_r.set_xlabel(r"State $x$")
    ax_b_r.set_ylabel(r"$\eta_{\mathrm{loc}}(x)$")

    # --- Panel (c): Left-Skewed Tails + Local Directional Decay Rate ---
    fig_utils.shade_tail_band(ax_c, y_low=1e-6, y_high=1e-2)
    fig_utils.mark_box_cutoff(ax_c, x_cut=4.0)
    fig_utils.plot_method_curve(ax_c, x_eval, np.maximum(ref_b, 1e-10), "Reference", scale="semilogy", y_floor=1e-10)
    for m_name in plot_names:
        fig_utils.plot_method_curve(ax_c, x_eval, preds_b[m_name], m_name, scale="semilogy", y_floor=1e-10)
    ax_c.set_xlim(-9.0, 6.5)
    ax_c.set_ylim(2e-7, 2.5)
    ax_c.yaxis.set_major_locator(mticker.FixedLocator([1e-6, 1e-4, 1e-2, 1e0]))
    ax_c.yaxis.set_minor_locator(mticker.NullLocator())
    ax_c.set_ylabel(r"$p(x, 1.5)$ (log)")
    ax_c.set_title(r"Left-skew ($\eta_+=4.2, \eta_-=2.1$)", pad=5, color=pal["black"])
    fig_utils.add_callout(
        ax_c, r"$\propto e^{2.1 x}$", xy=(-5.05, 2.2e-5), xytext=(-1.9, 1.3e-6),
        arrow=True, fontsize=5.4, bold=False, ha="center", rad=0.06, box_alpha=0.0,
    )
    fig_utils.add_callout(
        ax_c, r"$\propto e^{-4.2 x}$", xy=(1.95, 1.8e-5), xytext=(-0.4, 2.8e-5),
        arrow=True, fontsize=5.4, bold=False, ha="right", box_alpha=0.0,
    )
    fig_utils.add_panel_tag(ax_c, label="(c)", x=-0.16, y=1.13)

    ax_c_r.plot([-9.0, -2.0], [2.1, 2.1], color="#000000", ls=":", lw=0.85, zorder=2)
    ax_c_r.plot([1.6, 6.5], [4.2, 4.2], color="#000000", ls=":", lw=0.85, zorder=2)
    for m_name in ["Fractional-KRnet", "Adaptive-t-Flow", "Levy-Score-Operator", "SP-Levy-DeepONet"]:
        fig_utils.plot_method_curve(ax_c_r, x_eval, _local_exp_rate(preds_b[m_name], -2.0, 1.6), m_name, scale="linear")
    ax_c_r.set_ylim(0.0, 5.6)
    ax_c_r.set_yticks([1.0, 2.1, 4.2])
    ax_c_r.set_yticklabels(["1.0", "2.1", "4.2"])
    ax_c_r.set_xticks([-5, 0, 5])
    ax_c_r.set_xlabel(r"State $x$")
    ax_c_r.set_ylabel(r"$\eta_{\mathrm{loc}}(x)$")

    # --- Panel (d): 4-Scenario Directional (eta+, eta-) Rate Recovery & Matched Budget Parity ---
    ax_d.plot([0.0, 4.8], [0.0, 4.8], color="#000000", ls=":", lw=0.80, zorder=1)
    eta_true = np.array([[cc["eta_plus"], cc["eta_minus"]] for cc in TEST_CASES[:4]], dtype=float)
    short_names_k = ["KouA", "KouB", "KouC", "KouD"]
    lbl_specs_k = [(-0.14, 0.24, "right"), (-0.12, -0.35, "left"), (0.18, -0.18, "left"), (0.18, -0.16, "left")]

    ax_d.plot(eta_true[:, 0], eta_true[:, 1], "*", color="#E69F00", mec="#000000", mew=0.55, ms=8.5, zorder=9)
    for ci, sname in enumerate(short_names_k):
        dx_k, dy_k, ha_k = lbl_specs_k[ci]
        ax_d.text(eta_true[ci, 0] + dx_k, eta_true[ci, 1] + dy_k, sname, fontsize=5.1, color="#000000", ha=ha_k, va="center", zorder=10)

    eta_twin = slope_cache["SP-Levy-DeepONet"]
    eta_match = slope_cache["SP-Levy-Matched-1Rep"]
    for ci in range(len(short_names_k)):
        ax_d.plot(
            [eta_true[ci, 0], eta_twin[ci, 0]], [eta_true[ci, 1], eta_twin[ci, 1]],
            color="#64748B", ls=":", lw=0.75, zorder=8,
        )
        ax_d.plot(
            [eta_true[ci, 0], eta_match[ci, 0]], [eta_true[ci, 1], eta_match[ci, 1]],
            color="#94A3B8", ls=":", lw=0.65, zorder=8,
        )
    ax_d.plot(eta_twin[:, 0], eta_twin[:, 1], "o", color="#0072B2", mec="#000000", mew=0.50, ms=4.8, zorder=10)
    ax_d.plot(eta_match[:, 0], eta_match[:, 1], "D", color="#2B8CBE", mfc="white", mec="#0072B2", mew=1.05, ms=4.8, zorder=11)

    for bm_k, mk_b in [
        ("Levy-Score-Operator", "s"),
        ("Adaptive-t-Flow", "^"),
        ("SMM-Operator", "v"),
        ("Fractional-KRnet", "P"),
    ]:
        st_b = fig_utils.get_style(bm_k)
        eb = slope_cache[bm_k]
        ax_d.plot(eb[:, 0], eb[:, 1], marker=mk_b, color=st_b["color"], mec="#000000", mew=0.35, ms=3.3, ls="none", alpha=0.72, zorder=6)

    ax_d.text(3.30, 0.25, "Sub-exp. collapse\n(sym. baselines)", fontsize=4.8, color="#000000", ha="center", va="bottom")
    ax_d.text(3.65, 3.85, r"$\eta_+ = \eta_-$", fontsize=5.0, color="#000000", ha="center", va="center", rotation=45)
    h_d_leg = [
        Line2D([0], [0], marker="*", color="#E69F00", mec="#000000", mew=0.5, ms=7.0, ls="none", label="Exact Kou"),
        Line2D([0], [0], marker="o", color="#0072B2", mec="#000000", mew=0.5, ms=4.3, ls="none", label="SP (Twin)"),
        Line2D([0], [0], marker="D", color="#2B8CBE", mfc="white", mec="#0072B2", mew=1.0, ms=4.2, ls="none", label="SP (1-Rep)"),
        Line2D([0], [0], marker="s", color="#009E73", mec="#000000", mew=0.45, ms=3.5, ls="none", label="Levy-Sc."),
        Line2D([0], [0], marker="^", color="#882255", mec="#000000", mew=0.45, ms=3.5, ls="none", label="Adapt.-t"),
        Line2D([0], [0], marker="v", color="#D97706", mec="#000000", mew=0.45, ms=3.5, ls="none", label="SMM"),
        Line2D([0], [0], marker="P", color="#D55E00", mec="#000000", mew=0.45, ms=3.5, ls="none", label="F-KRnet"),
    ]
    ax_d.legend(handles=h_d_leg, loc="upper left", ncol=2, frameon=False, fontsize=4.6, handletextpad=0.18, columnspacing=0.35, labelspacing=0.14, borderpad=0.10)
    ax_d.set_xlim(0.0, 4.8)
    ax_d.set_ylim(0.0, 4.8)
    ax_d.set_xticks([0, 1, 2, 3, 4])
    ax_d.set_yticks([0, 1, 2, 3, 4])
    ax_d.set_xlabel(r"Recovered right rate $\hat{\eta}_+$")
    ax_d.set_ylabel(r"Recovered left rate $\hat{\eta}_-$")
    ax_d.set_title("4-scenario directional tail parity", pad=5, color=pal["black"])
    fig_utils.add_panel_tag(ax_d, label="(d)", x=-0.16, y=1.10)

    for ax_s in (ax_a, ax_a_r, ax_b, ax_b_r, ax_c, ax_c_r, ax_d):
        ax_s.spines["top"].set_visible(False)
        ax_s.spines["right"].set_visible(False)

    handles, labels = ax_a_r.get_legend_handles_labels()
    fig_utils.add_top_legend(fig, handles, labels, ncol=5, y=0.988, fontsize=6.2)
    pub_style.save_pub_figure(fig, str(out_dir / "fig6_benchmark2_kou_asymmetric"))
    plt.close(fig)

    print("\n=== Benchmark 2 (1D Asymmetric Kou Jump-Diffusion) Summary ===")
    for r in summary_rows:
        print(
            f"{r['model']:22s} | MassViol={r['mass_violation']:.2e} | Neg%={100*r['negativity_rate']:.2f}% "
            f"| TV={r['tv_dist']:.4f} | KL={r['kl_div']:.4f} | TailRelL2={r['tail_rel_l2']:.4f} "
            f"| AsymSlopeErr={r['asym_slope_err']:.3f}"
        )


if __name__ == "__main__":
    main()
