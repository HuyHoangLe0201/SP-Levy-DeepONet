"""Milestone 2A: 6-method Duffing operator comparison (PAPS-GMD, Transition-CNF, Single-Instance-PINN) & inference speedup."""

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
from experiments.run_benchmark1_duffing import TEST_CASES, make_test_phi  # noqa: E402
from experiments.train_utils import (  # noqa: E402
    aggregate_metrics,
    compute_rank_thresholds,
    eval_gmm_1d_torch,
    format_ranked_cell,
    predict_on_grid,
    sample_batch_phi_and_ic,
)
from src.baselines import (  # noqa: E402
    AdaptiveStudentTFlowOperator,
    CauchyBaseFlowOperator,
    GMDOperator,
    GaussianBaseFlowOperator,
    LevyScorePINNOperator,
    SMMOperator,
    ScorePINNOperator,
    SingleInstanceLogPINN,
)
from src.losses import compute_gauge_centered_log_pide_residual, compute_ic_loss_gibbs  # noqa: E402
from src.metrics import compute_all_metrics  # noqa: E402
from src.models import (  # noqa: E402
    BoxTruncatedGibbsDeepONet,
    CompactifiedGibbsDeepONet,
    OperatorInputs,
    SoftPenaltyPIDeepONet,
)
from src.reference_solvers import solve_1d_levy_pide_crank_nicolson  # noqa: E402
from src.utils import gauss_legendre_1d, load_config, resolve_device, set_seed  # noqa: E402


def _train_subgaussian_operator(
    model: torch.nn.Module,
    model_name: str,
    param_ranges: dict[str, tuple[float, float]],
    t_max: float,
    epochs: int,
    ic_warmup: int,
    batch_size: int,
    n_t: int,
    n_x: int,
    lr: float,
    lambda_ic: float,
    eps: float,
    n_local: int,
    n_bulk: int,
    omega: float,
    sensor_hw: float,
    num_sensors: int,
    device: torch.device,
    heavy_tail_collocation: bool = False,
) -> float:
    """Train GMD/SMM/Flow baselines on Duffing with fair bulk or heavy-tail collocation."""
    model = model.to(device)
    sensor_x = torch.linspace(-sensor_hw, sensor_hw, num_sensors, device=device)
    gl_n, gl_w, _, _ = gauss_legendre_1d(96, device=device)
    ic_x_nodes = gl_n * 6.0
    ic_w_nodes = (gl_w * 6.0).view(1, -1, 1)
    t_start = time.perf_counter()

    # Stage 1: Causal IC warmup
    warm_opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-5)
    warm_sched = torch.optim.lr_scheduler.CosineAnnealingLR(warm_opt, T_max=ic_warmup, eta_min=5e-4)
    for w_step in range(1, ic_warmup + 1):
        model.train()
        warm_opt.zero_grad(set_to_none=True)
        phi_w, p0_w, lp0_w = sample_batch_phi_and_ic(
            batch_size=16, sensor_x=sensor_x, param_ranges=param_ranges, ic_x_nodes=ic_x_nodes, is_ou=False, device=device
        )
        w_loss = compute_ic_loss_gibbs(model, ic_x_nodes.view(1, -1, 1).expand(16, -1, 1), lp0_w, p0_w, phi_w, ic_w_nodes)
        w_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
        warm_opt.step()
        warm_sched.step()
        if w_step == ic_warmup:
            print(f"[{model_name}] warmup {w_step:4d}/{ic_warmup} | ic_warm={w_loss.item():.4f} | {time.perf_counter()-t_start:.1f}s", flush=True)

    # Stage 2: PIDE operator training (80% self-adaptive bulk clamped to [-4, 4] + 20% uniform [-3.5, 3.5])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    ema_state: dict[str, torch.Tensor] | None = None
    n_bulk_col = max(1, int(round(0.80 * n_x)))
    n_unif_col = max(0, n_x - n_bulk_col)

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        phi, p0_ic, lp0_ic = sample_batch_phi_and_ic(
            batch_size=batch_size, sensor_x=sensor_x, param_ranges=param_ranges, ic_x_nodes=ic_x_nodes, is_ou=False, device=device
        )
        t_strata = (
            torch.arange(n_t, device=device, dtype=torch.float32).view(1, n_t, 1)
            + torch.rand(batch_size, n_t, 1, device=device)
        ) / float(n_t)
        t_col = (0.01 + (t_max - 0.01) * (t_strata ** 1.15)).requires_grad_(True)

        with torch.no_grad():
            b_col = model.encode_branch(phi)
            _, cp_col = model.compute_log_z_and_weights(t_col.detach(), phi, b_vec=b_col)
            if heavy_tail_collocation:
                is_near_gauss = ((phi.lambda_jump <= 1e-4) | (phi.alpha >= 1.95)).view(batch_size, 1, 1, 1)
                n_b = max(1, int(round(0.65 * n_x)))
                n_t_tail = max(0, n_x - n_b)
                xb_all, _, _ = model.sample_bulk_proposal(cp_col, n_x)
                xb_g = xb_all[:, :, :n_b, :].clamp(-2.5, 2.5)
                xg_flank = -2.5 + 5.0 * torch.rand(batch_size, n_t, n_t_tail, 1, device=device)
                x_gauss = torch.cat([xb_g, xg_flank], dim=2)
                xb_l = xb_all[:, :, :n_b, :].clamp(-10.0, 10.0)
                if n_t_tail > 0:
                    sg = torch.where(torch.rand(batch_size, n_t, n_t_tail, 1, device=device) < 0.5, -1.0, 1.0)
                    ls = (torch.arange(n_t_tail, device=device, dtype=xb_l.dtype).view(1, 1, n_t_tail, 1) + torch.rand(batch_size, n_t, n_t_tail, 1, device=device)) / float(n_t_tail)
                    x_levy = torch.cat([xb_l, sg * (3.5 + 6.5 * ls)], dim=2)
                else:
                    x_levy = xb_l
                x_col = torch.where(is_near_gauss, x_gauss, x_levy)
            else:
                x_bulk_col, _, _ = model.sample_bulk_proposal(cp_col, n_bulk_col)
                x_bulk_col = x_bulk_col.clamp(-4.0, 4.0)
                if n_unif_col > 0:
                    x_u = -3.5 + 7.0 * torch.rand(batch_size, n_t, n_unif_col, 1, device=device)
                    x_col = torch.cat([x_bulk_col, x_u], dim=2)
                else:
                    x_col = x_bulk_col
        x_col = x_col.detach().requires_grad_(True)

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
        x_det = x_col.detach()
        if heavy_tail_collocation:
            is_ng = ((phi.lambda_jump <= 1e-4) | (phi.alpha >= 1.95)).view(batch_size, 1, 1, 1)
            sw_g = 1.0 / (1.0 + 0.12 * (x_det ** 2) + 0.02 * (x_det ** 4))
            sw_l = 1.0 / (1.0 + 0.15 * (x_det ** 2))
            scale_w = torch.where(is_ng, sw_g, sw_l)
        else:
            scale_w = 1.0 / (1.0 + 0.12 * (x_det ** 2) + 0.02 * (x_det ** 4))
        loss_pde = F.huber_loss(res * scale_w, torch.zeros_like(res), delta=3.0)
        loss_ic = compute_ic_loss_gibbs(model, ic_x_nodes.view(1, -1, 1).expand(batch_size, -1, 1), lp0_ic, p0_ic, phi, ic_w_nodes)
        loss = loss_pde + lambda_ic * loss_ic

        if not math.isfinite(loss.item()) or loss_pde.item() > 5000.0:
            opt.zero_grad(set_to_none=True)
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        opt.step()
        sched.step()

        if epoch >= max(1, epochs // 3):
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
                f"[{model_name}] epoch {epoch:4d}/{epochs} | total={loss.item():.4f} pde={loss_pde.item():.4f} "
                f"ic={loss_ic.item():.4f} | {time.perf_counter()-t_start:.1f}s",
                flush=True,
            )

    if ema_state is not None:
        model.load_state_dict(ema_state)
    return time.perf_counter() - t_start


def _train_single_instance_caseb(
    model: SingleInstanceLogPINN,
    case: dict[str, float],
    t_max: float,
    ic_steps: int,
    epochs: int,
    n_t: int,
    n_x: int,
    lr: float,
    lambda_ic: float,
    eps: float,
    n_local: int,
    n_bulk: int,
    omega: float,
    sensor_hw: float,
    num_sensors: int,
    device: torch.device,
) -> float:
    """Train SingleInstanceLogPINN from scratch on fixed Case B instance (Score-fPINN paradigm)."""
    model = model.to(device)
    phi = make_test_phi(case, num_sensors, sensor_hw, device)
    gl_n, gl_w, _, _ = gauss_legendre_1d(96, device=device)
    ic_x_nodes = gl_n * 6.0
    ic_w_nodes = (gl_w * 6.0).view(1, -1, 1)
    m0 = torch.tensor([[case["m0"]]], device=device)
    s0 = torch.tensor([[case["s0"]]], device=device)
    p0_ic = eval_gmm_1d_torch(ic_x_nodes.view(1, -1), torch.ones((1, 1), device=device), m0, s0, m0, s0).unsqueeze(-1)
    lp0_ic = torch.log(p0_ic.clamp_min(1e-25))

    t_start = time.perf_counter()
    warm_opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-5)
    for _ in range(ic_steps):
        model.train()
        warm_opt.zero_grad(set_to_none=True)
        w_loss = compute_ic_loss_gibbs(model, ic_x_nodes.view(1, -1, 1), lp0_ic, p0_ic, phi, ic_w_nodes)
        w_loss.backward()
        warm_opt.step()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    n_bulk_l = max(1, int(round(0.70 * n_x)))
    n_tail_l = max(0, n_x - n_bulk_l)
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        t_strata = (torch.arange(n_t, device=device).view(1, n_t, 1) + torch.rand(1, n_t, 1, device=device)) / float(n_t)
        t_col = (0.01 + (t_max - 0.01) * (t_strata ** 1.15)).requires_grad_(True)
        with torch.no_grad():
            _, cp_col = model.compute_log_z_and_weights(t_col.detach(), phi)
            xb, _, _ = model.sample_bulk_proposal(cp_col, n_bulk_l)
            xb = xb.clamp(-11.0, 11.0)
            if n_tail_l > 0:
                signs = torch.where(torch.rand(1, n_t, n_tail_l, 1, device=device) < 0.5, -1.0, 1.0)
                ls = (torch.arange(n_tail_l, device=device).view(1, 1, n_tail_l, 1) + torch.rand(1, n_t, n_tail_l, 1, device=device)) / float(n_tail_l)
                x_col = torch.cat([xb, signs * (4.5 + 6.5 * ls)], dim=2)
            else:
                x_col = xb
        x_col = x_col.detach().requires_grad_(True)
        res, _ = compute_gauge_centered_log_pide_residual(
            model=model, x=x_col, t_slice=t_col, phi=phi, eps=eps, n_local=n_local, n_bulk=n_bulk, omega=omega, antithetic=True, gauge_centering=True
        )
        x_det = x_col.detach()
        scale_w = 1.0 / (1.0 + 0.25 * (x_det ** 2) + 0.02 * (x_det ** 4))
        loss_pde = F.huber_loss(res * scale_w, torch.zeros_like(res), delta=3.0)
        loss_ic = compute_ic_loss_gibbs(model, ic_x_nodes.view(1, -1, 1), lp0_ic, p0_ic, phi, ic_w_nodes)
        loss = loss_pde + lambda_ic * loss_ic
        if math.isfinite(loss.item()):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
        sched.step()
        if epoch == epochs:
            print(f"[B1/Single-Instance-PINN] epoch {epoch:4d}/{epochs} | total={loss.item():.4f} | {time.perf_counter()-t_start:.1f}s", flush=True)
    return time.perf_counter() - t_start


@torch.no_grad()
def _measure_100_query_time(
    model: torch.nn.Module,
    n_queries: int,
    sensor_hw: float,
    num_sensors: int,
    x_eval: np.ndarray,
    device: torch.device,
) -> float:
    model.eval()
    xs = torch.linspace(-sensor_hw, sensor_hw, num_sensors, device=device)
    p0_q = torch.exp(-0.5 * (xs / 0.6) ** 2) / (math.sqrt(2.0 * math.pi) * 0.6)
    p0_batch = p0_q.unsqueeze(0).expand(n_queries, num_sensors).clone()
    a_q = torch.linspace(-0.8, 0.8, n_queries, device=device)
    b_q = torch.linspace(0.6, 1.8, n_queries, device=device)
    D_q = torch.linspace(0.12, 0.45, n_queries, device=device)
    al_q = torch.linspace(1.35, 1.95, n_queries, device=device)
    la_q = torch.linspace(0.10, 0.45, n_queries, device=device)
    phi_q = OperatorInputs(p0_sensors=p0_batch, params=torch.stack([a_q, b_q, D_q, al_q, la_q], dim=-1))
    x_t = torch.tensor(x_eval, dtype=torch.float32, device=device).view(1, 1, -1, 1).expand(n_queries, 1, -1, 1)
    t_t = torch.full((n_queries, 1, 1), 2.0, dtype=torch.float32, device=device)

    _ = model.prob(x_t[:4], t_t[:4], OperatorInputs(p0_sensors=p0_batch[:4], params=phi_q.params[:4]))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    _ = model.prob(x_t, t_t, phi_q)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() - t0


def _write_table2_latex(summary_rows: list[dict], out_path: Path, case_b_sp_row: dict | None = None) -> None:
    metric_specs = [
        ("mass_violation", lambda v: f"{v:.2e}"),
        ("negativity_rate", lambda v: f"{100 * v:.2f}"),
        ("tv_dist", lambda v: f"{v:.4f}"),
        ("kl_div", lambda v: f"{v:.4f}"),
        ("wasserstein_1", lambda v: f"{v:.4f}"),
        ("tail_rel_l2", lambda v: f"{v:.3f}"),
        ("tail_exp_err", lambda v: f"{v:.3f}"),
        ("query100_time_s", lambda v: f"{v:.3f}" if v < 10.0 else f"{v:.1f}"),
    ]
    flow_models = {"Adaptive-t-Flow", "Fractional-KRnet", "Transition-CNF"}
    op_rows = [r for r in summary_rows if r["model"] != "Single-Instance-PINN*"]

    lines = [
        r"\begin{table*}[!htbp]",
        r"\centering",
        r"\caption{Benchmark~1 comparison across eleven methods on the 1D nonlinear Duffing PIDE ($^\ddagger$Case~B zero-retraining inference; $^*$Case~B per-query retraining).}",
        r"\label{tab:duffing_6methods}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"\relax Method & Mass Viol.\ $\downarrow$ & Neg.\ (\%) $\downarrow$ & TV $\downarrow$ & KL $\downarrow$ & $W_1$ $\downarrow$ & Tail Rel-$L^2$ $\downarrow$ & $|\hat{\kappa}-\kappa|$ $\downarrow$ & 100-Query (s) $\downarrow$ \\",
        r"\midrule",
    ]
    for r in op_rows:
        cells = [("--" if math.isnan(float(r[k])) else fn(float(r[k]))) for k, fn in metric_specs]
        if r["model"] in flow_models:
            cells[0] = f"{cells[0]}$^\\dagger$"
        lines.append(f"\\relax {r['model']} & " + " & ".join(cells) + r" \\")
    ref_rows = [r for r in summary_rows if r["model"] == "Single-Instance-PINN*"]
    if case_b_sp_row is not None or ref_rows:
        lines.append(r"\midrule")
        if case_b_sp_row is not None:
            sp_cells = [("--" if math.isnan(float(case_b_sp_row[k])) else fn(float(case_b_sp_row[k]))) for k, fn in metric_specs]
            lines.append(r"\relax SP-Levy-DeepONet (Case B)$^\ddagger$ & " + " & ".join(sp_cells) + r" \\")
        for r in ref_rows:
            cells = [("--" if math.isnan(float(r[k])) else fn(float(r[k]))) for k, fn in metric_specs]
            lines.append(f"\\relax {r['model']} & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table*}"])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--only-retrain-cnf", action="store_true")
    parser.add_argument("--reuse-cached-subgaussian", action="store_true")
    parser.add_argument("--retrain-only", type=str, default="")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    device = resolve_device(cfg["device"])

    m1_dir = ROOT / "results" / "milestone1"
    out_dir = ROOT / "results" / "milestone2"
    out_dir.mkdir(parents=True, exist_ok=True)

    prob_cfg = cfg["problem"]
    model_cfg = cfg["model"]
    levy_cfg = cfg["levy_operator"]
    train_cfg = cfg["training"]
    eval_cfg = cfg["evaluation"]

    epochs = int(train_cfg["epochs"])
    batch_size = int(train_cfg["batch_size_params"])
    n_t = int(train_cfg["collocation_t"])
    n_x = int(train_cfg["collocation_x"])
    n_local = int(levy_cfg["local_jump_samples_n1"])
    n_bulk = int(levy_cfg["shared_bulk_samples_n2"])
    ic_warmup = int(train_cfg.get("ic_warmup_steps", 350))
    lr = float(train_cfg["learning_rate"])
    lambda_ic = float(train_cfg["lambda_ic"])
    eps = float(levy_cfg["singularity_cutoff_eps"])
    omega = float(levy_cfg["mis_defensive_omega"])

    branch_h = [int(h) for h in model_cfg["branch_hidden_dims"]]
    trunk_h = [int(h) for h in model_cfg["trunk_hidden_dims"]]
    latent_dim = int(model_cfg["latent_dim_r"])
    fourier_feat = int(model_cfg["fourier_features"])
    act_fn = str(model_cfg["activation"])
    num_sensors = int(model_cfg["branch_sensors"])
    sensor_hw = float(prob_cfg["sensor_domain_x"][1])
    eval_hw = float(prob_cfg["eval_domain_x"][1])
    t_max = float(prob_cfg["domain_t"][1])

    param_ranges = {
        "a": tuple(prob_cfg["stiffness_linear_range"]),
        "b": tuple(prob_cfg["stiffness_nonlinear_range"]),
        "D": tuple(prob_cfg["diffusion_range"]),
        "alpha": tuple(prob_cfg["levy_alpha_range"]),
        "lambda_jump": tuple(prob_cfg["jump_intensity_range"]),
    }

    # Load verified Milestone 1 operator models cleanly
    m1_summary = json.loads((m1_dir / "benchmark1_duffing_summary.json").read_text(encoding="utf-8"))
    m1_times = {r["model"]: float(r["train_time_s"]) for r in m1_summary["summary"]}

    sp_model = CompactifiedGibbsDeepONet(
        num_sensors=num_sensors, branch_hidden_dims=branch_h, trunk_hidden_dims=trunk_h,
        latent_dim=latent_dim, fourier_features=fourier_feat, activation=act_fn,
        ell=float(prob_cfg["compactification_scale_ell"]), drift_degree_gamma=int(prob_cfg["drift_degree_gamma"]),
        t_max=t_max, n_quadrature=int(model_cfg["normalization_quadrature_points"]),
        tail_exponent_correction=bool(model_cfg["tail_exponent_correction"]),
    )
    sp_model.load_state_dict(torch.load(m1_dir / "b1_sp_levy_deeponet.pt", map_location=device, weights_only=True))

    box_model = BoxTruncatedGibbsDeepONet(
        num_sensors=num_sensors, branch_hidden_dims=branch_h, trunk_hidden_dims=trunk_h,
        latent_dim=latent_dim, fourier_features=fourier_feat, activation=act_fn,
        box_half_width=4.0, t_max=t_max, n_quadrature=int(model_cfg["normalization_quadrature_points"]),
    )
    box_model.load_state_dict(torch.load(m1_dir / "b1_box_truncated_log.pt", map_location=device, weights_only=True))

    soft_model = SoftPenaltyPIDeepONet(
        num_sensors=num_sensors, branch_hidden_dims=branch_h, trunk_hidden_dims=trunk_h,
        latent_dim=latent_dim, fourier_features=fourier_feat, activation=act_fn,
        coord_scale=4.0, t_max=t_max,
    )
    soft_model.load_state_dict(torch.load(m1_dir / "b1_soft_penalty_deeponet.pt", map_location=device, weights_only=True))

    # Load or train Proposition 1.2 & heavy-tailed baselines: SMM-Operator, Fractional-KRnet, PAPS-GMD, Transition-CNF
    prev_m2_times: dict[str, float] = {}
    m2_sum_path = out_dir / "duffing_6methods_summary.json"
    if m2_sum_path.exists():
        prev_m2_sum = json.loads(m2_sum_path.read_text(encoding="utf-8"))
        prev_m2_times = {r["model"]: float(r["train_time_s"]) for r in prev_m2_sum.get("summary", [])}
    retrain_set = {s.strip() for s in args.retrain_only.split(",") if s.strip()}

    set_seed(int(cfg["seed"]))
    at_model = AdaptiveStudentTFlowOperator(
        num_sensors=num_sensors, num_params=5, branch_hidden_dims=branch_h, trunk_hidden_dims=trunk_h,
        latent_dim=latent_dim, n_radial=8, activation=act_fn, t_max=t_max,
    )
    at_ckpt = out_dir / "b1_adaptive_t_flow.pt"
    force_at = "Adaptive-t-Flow" in retrain_set
    if (not force_at) and (args.plot_only or args.reuse_cached_subgaussian or args.eval_only or bool(retrain_set)) and at_ckpt.exists() and "Adaptive-t-Flow" in prev_m2_times:
        at_model.load_state_dict(torch.load(at_ckpt, map_location=device, weights_only=True))
        at_time = prev_m2_times["Adaptive-t-Flow"]
        print("[B1/Adaptive-t-Flow] loaded cached checkpoint.", flush=True)
    else:
        at_time = _train_subgaussian_operator(
            at_model, "B1/Adaptive-t-Flow", param_ranges, t_max, epochs, ic_warmup, batch_size,
            n_t, n_x, lr, lambda_ic, eps, n_local, n_bulk, omega, sensor_hw, num_sensors, device,
            heavy_tail_collocation=True,
        )
        torch.save(at_model.state_dict(), at_ckpt)

    set_seed(int(cfg["seed"]))
    smm_model = SMMOperator(
        num_sensors=num_sensors, num_params=5, branch_hidden_dims=branch_h, trunk_hidden_dims=trunk_h,
        latent_dim=latent_dim, n_components=12, activation=act_fn, t_max=t_max,
    )
    smm_ckpt = out_dir / "b1_smm_operator.pt"
    if ("SMM-Operator" not in retrain_set) and (args.plot_only or args.reuse_cached_subgaussian or args.eval_only or bool(retrain_set)) and smm_ckpt.exists() and "SMM-Operator" in prev_m2_times:
        smm_model.load_state_dict(torch.load(smm_ckpt, map_location=device, weights_only=True))
        smm_time = prev_m2_times["SMM-Operator"]
        print("[B1/SMM-Operator] loaded cached checkpoint.", flush=True)
    else:
        smm_time = _train_subgaussian_operator(
            smm_model, "B1/SMM-Operator", param_ranges, t_max, epochs, ic_warmup, batch_size,
            n_t, n_x, lr, lambda_ic, eps, n_local, n_bulk, omega, sensor_hw, num_sensors, device,
            heavy_tail_collocation=True,
        )
        torch.save(smm_model.state_dict(), smm_ckpt)

    set_seed(int(cfg["seed"]))
    fkr_model = CauchyBaseFlowOperator(
        num_sensors=num_sensors, num_params=5, branch_hidden_dims=branch_h, trunk_hidden_dims=trunk_h,
        latent_dim=latent_dim, n_radial=8, activation=act_fn, t_max=t_max,
    )
    fkr_ckpt = out_dir / "b1_fractional_krnet.pt"
    if ("Fractional-KRnet" not in retrain_set) and (args.plot_only or args.reuse_cached_subgaussian or args.eval_only or bool(retrain_set)) and fkr_ckpt.exists() and "Fractional-KRnet" in prev_m2_times:
        fkr_model.load_state_dict(torch.load(fkr_ckpt, map_location=device, weights_only=True))
        fkr_time = prev_m2_times["Fractional-KRnet"]
        print("[B1/Fractional-KRnet] loaded cached checkpoint.", flush=True)
    else:
        fkr_time = _train_subgaussian_operator(
            fkr_model, "B1/Fractional-KRnet", param_ranges, t_max, epochs, ic_warmup, batch_size,
            n_t, n_x, lr, lambda_ic, eps, n_local, n_bulk, omega, sensor_hw, num_sensors, device,
            heavy_tail_collocation=True,
        )
        torch.save(fkr_model.state_dict(), fkr_ckpt)

    set_seed(int(cfg["seed"]))
    gmd_model = GMDOperator(
        num_sensors=num_sensors, num_params=5, branch_hidden_dims=branch_h, trunk_hidden_dims=trunk_h,
        latent_dim=latent_dim, n_components=12, activation=act_fn, t_max=t_max,
    )
    gmd_ckpt = out_dir / "b1_paps_gmd.pt"
    if ("PAPS-GMD" not in retrain_set) and (args.plot_only or args.only_retrain_cnf or args.reuse_cached_subgaussian or args.eval_only or bool(retrain_set)) and gmd_ckpt.exists() and "PAPS-GMD" in prev_m2_times:
        gmd_model.load_state_dict(torch.load(gmd_ckpt, map_location=device, weights_only=True))
        gmd_time = prev_m2_times["PAPS-GMD"]
        print("[B1/PAPS-GMD] loaded cached checkpoint.", flush=True)
    else:
        gmd_time = _train_subgaussian_operator(
            gmd_model, "B1/PAPS-GMD", param_ranges, t_max, epochs, ic_warmup, batch_size,
            n_t, n_x, lr, lambda_ic, eps, n_local, n_bulk, omega, sensor_hw, num_sensors, device,
        )
        torch.save(gmd_model.state_dict(), gmd_ckpt)

    set_seed(int(cfg["seed"]))
    cnf_model = GaussianBaseFlowOperator(
        num_sensors=num_sensors, num_params=5, branch_hidden_dims=branch_h, trunk_hidden_dims=trunk_h,
        latent_dim=latent_dim, n_radial=8, activation=act_fn, t_max=t_max,
    )
    cnf_ckpt = out_dir / "b1_transition_cnf.pt"
    if ("Transition-CNF" not in retrain_set) and (args.plot_only or args.reuse_cached_subgaussian or args.eval_only or bool(retrain_set)) and cnf_ckpt.exists() and "Transition-CNF" in prev_m2_times:
        cnf_model.load_state_dict(torch.load(cnf_ckpt, map_location=device, weights_only=True))
        cnf_time = prev_m2_times["Transition-CNF"]
        print("[B1/Transition-CNF] loaded cached checkpoint.", flush=True)
    else:
        cnf_time = _train_subgaussian_operator(
            cnf_model, "B1/Transition-CNF", param_ranges, t_max, epochs, ic_warmup, batch_size,
            n_t, n_x, lr, lambda_ic, eps, n_local, n_bulk, omega, sensor_hw, num_sensors, device,
        )
        torch.save(cnf_model.state_dict(), cnf_ckpt)

    set_seed(int(cfg["seed"]))
    score_model = ScorePINNOperator(
        num_sensors=num_sensors, num_params=5, branch_hidden_dims=branch_h, trunk_hidden_dims=trunk_h,
        latent_dim=latent_dim, fourier_features=fourier_feat, activation=act_fn,
        ell=float(prob_cfg["compactification_scale_ell"]), t_max=t_max,
        n_quadrature=int(model_cfg["normalization_quadrature_points"]),
    )
    score_ckpt = out_dir / "b1_score_pinn_operator.pt"
    if ("Score-PINN-Operator" not in retrain_set) and (args.plot_only or args.eval_only or bool(retrain_set)) and score_ckpt.exists() and "Score-PINN-Operator" in prev_m2_times:
        score_model.load_state_dict(torch.load(score_ckpt, map_location=device, weights_only=True))
        score_time = prev_m2_times["Score-PINN-Operator"]
        print("[B1/Score-PINN-Operator] loaded cached checkpoint.", flush=True)
    else:
        score_time = _train_subgaussian_operator(
            score_model, "B1/Score-PINN-Operator", param_ranges, t_max, epochs, ic_warmup, batch_size,
            n_t, n_x, lr, lambda_ic, eps, n_local, n_bulk, omega, sensor_hw, num_sensors, device,
            heavy_tail_collocation=False,
        )
        torch.save(score_model.state_dict(), score_ckpt)

    set_seed(int(cfg["seed"]))
    levy_score_model = LevyScorePINNOperator(
        num_sensors=num_sensors, num_params=5, branch_hidden_dims=branch_h, trunk_hidden_dims=trunk_h,
        latent_dim=latent_dim, fourier_features=fourier_feat, activation=act_fn,
        ell=float(prob_cfg["compactification_scale_ell"]), t_max=t_max,
        n_quadrature=int(model_cfg["normalization_quadrature_points"]),
    )
    levy_score_ckpt = out_dir / "b1_levy_score_operator.pt"
    if ("Levy-Score-Operator" not in retrain_set) and (args.plot_only or args.eval_only or bool(retrain_set)) and levy_score_ckpt.exists() and "Levy-Score-Operator" in prev_m2_times:
        levy_score_model.load_state_dict(torch.load(levy_score_ckpt, map_location=device, weights_only=True))
        levy_score_time = prev_m2_times["Levy-Score-Operator"]
        print("[B1/Levy-Score-Operator] loaded cached checkpoint.", flush=True)
    else:
        levy_score_time = _train_subgaussian_operator(
            levy_score_model, "B1/Levy-Score-Operator", param_ranges, t_max, epochs, ic_warmup, batch_size,
            n_t, n_x, lr, lambda_ic, eps, n_local, n_bulk, omega, sensor_hw, num_sensors, device,
            heavy_tail_collocation=True,
        )
        torch.save(levy_score_model.state_dict(), levy_score_ckpt)

    # Train Single-Instance-PINN on CaseB
    set_seed(int(cfg["seed"]))
    case_b = TEST_CASES[1]
    single_model = SingleInstanceLogPINN(
        hidden_dims=trunk_h + [trunk_h[-1]], fourier_features=fourier_feat, activation=act_fn,
        ell=float(prob_cfg["compactification_scale_ell"]), drift_degree_gamma=3,
        t_max=t_max, n_quadrature=int(model_cfg["normalization_quadrature_points"]),
        ic_s0=float(case_b["s0"]),
    )
    single_ckpt = out_dir / "b1_single_instance_caseb.pt"
    if ("Single-Instance-PINN*" not in retrain_set) and (args.plot_only or args.only_retrain_cnf or args.reuse_cached_subgaussian or args.eval_only or bool(retrain_set)) and single_ckpt.exists() and "Single-Instance-PINN*" in prev_m2_times:
        single_model.load_state_dict(torch.load(single_ckpt, map_location=device, weights_only=True))
        single_time = prev_m2_times["Single-Instance-PINN*"]
        print("[B1/Single-Instance-PINN*] loaded cached checkpoint.", flush=True)
    else:
        single_time = _train_single_instance_caseb(
            single_model, case_b, t_max, 250, epochs, 6, n_x, lr, lambda_ic, eps, n_local, n_bulk, omega,
            sensor_hw, num_sensors, device,
        )
        torch.save(single_model.state_dict(), single_ckpt)

    op_models = {
        "SP-Levy-DeepONet": (sp_model, m1_times["SP-Levy-DeepONet"]),
        "Levy-Score-Operator": (levy_score_model, levy_score_time),
        "Adaptive-t-Flow": (at_model, at_time),
        "SMM-Operator": (smm_model, smm_time),
        "Score-PINN-Operator": (score_model, score_time),
        "Fractional-KRnet": (fkr_model, fkr_time),
        "PAPS-GMD": (gmd_model, gmd_time),
        "Transition-CNF": (cnf_model, cnf_time),
        "Box-Truncated-Log": (box_model, m1_times["Box-Truncated-Log"]),
        "Soft-Penalty-DeepONet": (soft_model, m1_times["Soft-Penalty-DeepONet"]),
    }

    # Precompute / load deterministic float64 reference solutions
    t_evals = [2.0] if args.plot_only else [0.5, 1.0, 2.0]
    cases_for_ref = [case_b] if args.plot_only else TEST_CASES
    x_eval = np.linspace(-eval_hw, eval_hw, 601)
    fig5_cache_path = ROOT / "results" / "revision" / "_plot_cache" / "fig5_m2_duffing_cache.npz"
    fig5_cache_path.parent.mkdir(parents=True, exist_ok=True)
    ref_cache: dict[str, dict[float, np.ndarray]] = {}
    if args.plot_only and fig5_cache_path.exists():
        lc5 = np.load(fig5_cache_path)
        ref_cache[case_b["name"]] = {2.0: lc5["case_b_20"]}
    else:
        for case in cases_for_ref:
            m0, s0 = case["m0"], case["s0"]
            p0_fn = lambda x, m=m0, s=s0: np.exp(-0.5 * ((x - m) / s) ** 2) / (math.sqrt(2.0 * math.pi) * s)
            x_ref, res_ref = solve_1d_levy_pide_crank_nicolson(
                p0_fn=p0_fn, a=case["a"], b=case["b"], D=case["D"], alpha=case["alpha"],
                lambda_jump=case["lam"], t_eval=t_evals, x_max=20.0, nx=801, dt=0.004,
            )
            ref_cache[case["name"]] = {t_v: np.interp(x_eval, x_ref, res_ref[t_v]) for t_v in t_evals}
        if case_b["name"] in ref_cache and 2.0 in ref_cache[case_b["name"]]:
            np.savez(fig5_cache_path, case_b_20=ref_cache[case_b["name"]][2.0])

    tail_rng = tuple(float(v) for v in eval_cfg["tail_threshold_range"])
    summary_rows: list[dict[str, float | str]] = []
    speedup_dict: dict[str, float] = {}

    if args.plot_only:
        summary_rows = json.loads(m2_sum_path.read_text(encoding="utf-8")).get("summary", [])
        speedup_dict = json.loads((out_dir / "inference_speedup.json").read_text(encoding="utf-8"))
        for m_name, (mdl, _) in op_models.items():
            mdl.to(device)
            mdl.eval()
    else:
        all_rows: list[dict[str, float | str]] = []
        for name, (mdl, tr_s) in op_models.items():
            q100_s = _measure_100_query_time(mdl, 100, sensor_hw, num_sensors, x_eval, device)
            speedup_dict[name] = q100_s
            model_rows = []
            for case in TEST_CASES:
                phi = make_test_phi(case, num_sensors, sensor_hw, device)
                kappa_true = (case["alpha"] + 2.0) if (case["lam"] > 0.0 and case["alpha"] < 2.0) else None
                for t_val in t_evals:
                    p_true = ref_cache[case["name"]][t_val]
                    p_pred, mass_w = predict_on_grid(mdl, phi, x_eval, t_val, device=device)
                    m = compute_all_metrics(x_eval, p_pred, p_true, kappa_true=kappa_true, tail_range=tail_rng, whole_space_mass=mass_w)
                    all_rows.append({"model": name, "case": case["name"], "t": t_val, **m})
                    model_rows.append(m)
            agg = aggregate_metrics(model_rows)
            summary_rows.append({"model": name, "train_time_s": tr_s, "query100_time_s": q100_s, **agg})

        # Evaluate Single-Instance-PINN on CaseB only; 100-query wall-clock = 100 * retraining time
        phi_b_eval = make_test_phi(case_b, num_sensors, sensor_hw, device)
        single_rows = []
        for t_val in t_evals:
            p_true = ref_cache[case_b["name"]][t_val]
            p_pred, mass_w = predict_on_grid(single_model, phi_b_eval, x_eval, t_val, device=device)
            m = compute_all_metrics(x_eval, p_pred, p_true, kappa_true=3.5, tail_range=tail_rng, whole_space_mass=mass_w)
            all_rows.append({"model": "Single-Instance-PINN*", "case": case_b["name"], "t": t_val, **m})
            single_rows.append(m)
        q100_single = 100.0 * single_time
        speedup_dict["Single-Instance-PINN*"] = q100_single
        speedup_dict["speedup_vs_single_instance"] = q100_single / max(speedup_dict["SP-Levy-DeepONet"], 1e-6)
        summary_rows.append({"model": "Single-Instance-PINN*", "train_time_s": single_time, "query100_time_s": q100_single, **aggregate_metrics(single_rows)})

        with (out_dir / "duffing_6methods_metrics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        with (out_dir / "duffing_6methods_summary.json").open("w", encoding="utf-8") as f:
            json.dump({"summary": summary_rows}, f, indent=2)
        with (out_dir / "inference_speedup.json").open("w", encoding="utf-8") as f:
            json.dump(speedup_dict, f, indent=2)
        _write_table2_latex(summary_rows, out_dir / "table2_duffing_6methods.tex")

    phi_b = make_test_phi(case_b, num_sensors, sensor_hw, device)

    # Load cached CMS MC for CaseB
    mc_cache = m1_dir / f"b1_cms_mc_n{int(eval_cfg['mc_samples_reference'])}_s{int(cfg['seed'])}.npz"
    loaded_mc = np.load(mc_cache)
    mc_centers, pdf_mc = loaded_mc["mc_centers"], loaded_mc["pdf_mc"]

    # Plot Figure 5: 2x2 Proposition 1 Structural Diagnostics & 11-Method Pareto Master Plate
    import csv as _csv
    import matplotlib.ticker as mticker
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    from matplotlib.lines import Line2D

    fig, _dummy_ax, pal = fig_utils.make_paper_figure(
        nrows=1, ncols=1, aspect=0.71, style_fn=pub_style.apply_pub_style
    )
    fig.clf()
    fig.set_layout_engine(None)
    fig.set_size_inches(fig_utils.PAPER_WIDTH_IN, fig_utils.PAPER_WIDTH_IN * 0.71)

    gs_outer = GridSpec(
        2, 2, figure=fig, left=0.082, right=0.985, top=0.855, bottom=0.090,
        wspace=0.29, hspace=0.35,
    )

    def _split_col_5(spec, hr: tuple[float, float] = (2.05, 1.00)):
        gs_col = GridSpecFromSubplotSpec(2, 1, subplot_spec=spec, height_ratios=list(hr), hspace=0.09)
        ax_top = fig.add_subplot(gs_col[0])
        ax_bot = fig.add_subplot(gs_col[1], sharex=ax_top)
        ax_top.tick_params(labelbottom=False, colors="#000000", labelsize=6.5)
        ax_bot.tick_params(colors="#000000", labelsize=6.5)
        for ax_c in (ax_top, ax_bot):
            ax_c.xaxis.label.set_size(7.4)
            ax_c.yaxis.label.set_size(7.4)
            ax_c.title.set_size(7.9)
            ax_c.title.set_color("#000000")
        return ax_top, ax_bot

    ax_a, ax_a_r = _split_col_5(gs_outer[0, 0])
    ax_b, ax_b_r = _split_col_5(gs_outer[0, 1])

    # Panel (c): Single Clean Log-Log Pareto Frontier (Continuous time axis, zero broken-axis clutter)
    ax_c = fig.add_subplot(gs_outer[1, 0])
    ax_c.tick_params(colors="#000000", labelsize=6.5)
    ax_c.xaxis.label.set_size(7.4)
    ax_c.yaxis.label.set_size(7.4)
    ax_c.title.set_size(7.9)
    ax_c.title.set_color("#000000")

    ax_d = fig.add_subplot(gs_outer[1, 1])
    ax_d.tick_params(colors="#000000", labelsize=6.5)
    ax_d.xaxis.label.set_size(7.4)
    ax_d.yaxis.label.set_size(7.4)
    ax_d.title.set_size(7.9)
    ax_d.title.set_color("#000000")

    plot_names = [
        "SP-Levy-DeepONet",
        "Levy-Score-Operator",
        "Adaptive-t-Flow",
        "SMM-Operator",
        "Score-PINN-Operator",
        "Fractional-KRnet",
        "PAPS-GMD",
        "Transition-CNF",
    ]
    preds_b: dict[str, np.ndarray] = {}
    for m_name in plot_names:
        preds_b[m_name], _ = predict_on_grid(op_models[m_name][0], phi_b, x_eval, 2.0, device=device)

    ref_b20 = ref_cache[case_b["name"]][2.0]

    # --- Panel (a): Case B Core + Pointwise Residual ---
    fig_utils.plot_method_curve(ax_a, x_eval, ref_b20, "Reference", label="PIDE Ref", scale="linear")
    fig_utils.plot_mc_markers(ax_a, mc_centers, pdf_mc, label="CMS MC", step=3, scale="linear", ms=2.5)
    for m_name in plot_names:
        fig_utils.plot_method_curve(ax_a, x_eval, preds_b[m_name], m_name, label=m_name, scale="linear")
    ax_a.set_xlim(-3.5, 3.5)
    ax_a.set_ylim(-0.02, 0.62)
    ax_a.set_yticks([0.0, 0.3, 0.6])
    ax_a.set_ylabel(r"Density $p(x, 2.0)$")
    ax_a.set_title(r"Bistable Duffing ($\alpha=1.5$)", pad=5, color=pal["black"])
    fig_utils.add_panel_tag(ax_a, label="(a)", x=-0.16, y=1.13)

    ax_a_r.axhline(0.0, color="#000000", ls=":", lw=0.75, zorder=2)
    for m_name in ["Transition-CNF", "Fractional-KRnet", "Adaptive-t-Flow", "Levy-Score-Operator", "SP-Levy-DeepONet"]:
        fig_utils.plot_method_curve(ax_a_r, x_eval, preds_b[m_name] - ref_b20, m_name, scale="linear")
    ax_a_r.set_ylim(-0.34, 0.34)
    ax_a_r.set_yticks([-0.2, 0.0, 0.2])
    ax_a_r.set_xticks([-3, 0, 3])
    ax_a_r.set_xlabel(r"State $x$")
    ax_a_r.set_ylabel(r"$\Delta p$")

    # --- Panel (b): Proposition 1 Semi-Log Breakdown + Local Tail Exponent kappa_loc ---
    fig_utils.shade_tail_band(ax_b, y_low=1e-6, y_high=1e-2)
    fig_utils.plot_method_curve(ax_b, x_eval, np.maximum(ref_b20, 1e-10), "Reference", scale="semilogy", y_floor=1e-10)
    for m_name in plot_names:
        fig_utils.plot_method_curve(ax_b, x_eval, preds_b[m_name], m_name, scale="semilogy", y_floor=1e-10)
    ax_b.set_xlim(-12.0, 12.0)
    ax_b.set_ylim(3e-8, 3.5)
    ax_b.yaxis.set_major_locator(mticker.FixedLocator([1e-6, 1e-4, 1e-2, 1e0]))
    ax_b.yaxis.set_minor_locator(mticker.NullLocator())
    ax_b.set_ylabel(r"$p(x, 2.0)$ (log)")
    ax_b.set_title("Proposition 1 tail breakdown", pad=5, color=pal["black"])
    fig_utils.add_callout(
        ax_b, "Cauchy overshoot", xy=(-8.8, 1.35e-3), xytext=(-11.5, 0.14),
        arrow=True, fontsize=5.3, bold=False, ha="left", rad=0.08, box_alpha=0.0,
    )
    fig_utils.add_callout(
        ax_b, "Gaussian plunge", xy=(-4.75, 3.2e-6), xytext=(0.0, 2.2e-6),
        arrow=True, fontsize=5.2, bold=False, ha="center", box_alpha=0.0,
    )
    fig_utils.add_callout(
        ax_b, r"Exact $|x|^{-4.5}$", xy=(8.6, 4.2e-6), xytext=(11.5, 1.0e-7),
        arrow=True, fontsize=5.3, bold=False, ha="right", va="bottom", box_alpha=0.0,
    )
    fig_utils.add_panel_tag(ax_b, label="(b)", x=-0.16, y=1.13)

    def _local_duff_kappa(p_arr: np.ndarray) -> np.ndarray:
        abs_x = np.abs(x_eval)
        lp = np.log(np.maximum(p_arr, 1e-18))
        d_lp = np.gradient(lp, x_eval)
        k_arr = -np.sign(x_eval) * abs_x * d_lp - 1.0
        return np.where((abs_x >= 3.5) & (p_arr > 1e-14) & (k_arr >= 0.5) & (k_arr <= 6.15), k_arr, np.nan)

    ax_b_r.axhline(3.5, color="#000000", ls=":", lw=1.05, zorder=2)
    for m_name in ["Transition-CNF", "Fractional-KRnet", "Adaptive-t-Flow", "Levy-Score-Operator", "SP-Levy-DeepONet"]:
        fig_utils.plot_method_curve(ax_b_r, x_eval, _local_duff_kappa(preds_b[m_name]), m_name, scale="linear")
    ax_b_r.set_ylim(0.5, 6.2)
    ax_b_r.set_yticks([1.5, 3.5, 5.5])
    ax_b_r.set_yticklabels(["1.5", "3.5", "5.5"])
    ax_b_r.set_xticks([-10, -5, 0, 5, 10])
    ax_b_r.set_xlabel(r"State $x$")
    ax_b_r.set_ylabel(r"$\kappa_{\mathrm{loc}}(x)$")

    # --- Panel (c): Single Clean Continuous Log-Log Accuracy-Latency Pareto Frontier ---
    row_map = {r["model"]: r for r in summary_rows}
    pareto_specs = [
        ("SP-Levy-DeepONet", "#0072B2", fig_utils.METHOD_MARKERS["SP-Levy-DeepONet"], 6.2, "SP-Levy"),
        ("Levy-Score-Operator", "#009E73", fig_utils.METHOD_MARKERS["Levy-Score-Operator"], 3.4, "Levy-Sc."),
        ("Adaptive-t-Flow", "#882255", fig_utils.METHOD_MARKERS["Adaptive-t-Flow"], 3.4, "Adapt.-t"),
        ("SMM-Operator", "#D97706", fig_utils.METHOD_MARKERS["SMM-Operator"], 3.4, "SMM"),
        ("Score-PINN-Operator", "#6A51A3", fig_utils.METHOD_MARKERS["Score-PINN-Operator"], 3.4, "Score"),
        ("Fractional-KRnet", "#D55E00", fig_utils.METHOD_MARKERS["Fractional-KRnet"], 3.4, "F-KRnet"),
        ("PAPS-GMD", "#CC79A7", fig_utils.METHOD_MARKERS["PAPS-GMD"], 3.4, "PAPS"),
        ("Transition-CNF", "#2B8CBE", fig_utils.METHOD_MARKERS["Transition-CNF"], 3.4, "T-CNF"),
        ("Box-Truncated-Log", "#57606A", fig_utils.METHOD_MARKERS["Box-Truncated-Log"], 3.4, "Box"),
        ("Soft-Penalty-DeepONet", "#993404", fig_utils.METHOD_MARKERS["Soft-Penalty-DeepONet"], 3.4, "Soft"),
    ]

    def _step_pareto_frontier(pts: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
        pts_s = sorted(pts, key=lambda p: p[0])
        fx, fy = [], []
        best_y = float("inf")
        for px, py in pts_s:
            if py < best_y:
                fx.append(px)
                fy.append(py)
                best_y = py
        return np.asarray(fx, dtype=float), np.asarray(fy, dtype=float)

    pts_tl = []
    for key_m, col_m, mk_m, ms_m, _short_m in pareto_specs:
        r_m = row_map[key_m]
        qt = float(r_m["query100_time_s"])
        tl = min(float(r_m["tail_rel_l2"]), 6100.0)
        pts_tl.append((qt, tl))
        is_hero = key_m == "SP-Levy-DeepONet"
        ax_c.loglog(
            [qt], [tl],
            marker=mk_m,
            color=col_m,
            mec="#000000",
            mew=0.55 if is_hero else 0.35,
            ms=ms_m,
            alpha=1.0 if is_hero else 0.72,
            linestyle="none",
            zorder=8 if is_hero else 5,
        )

    with (out_dir / "duffing_6methods_metrics.csv").open("r", encoding="utf-8") as f_csv:
        sp_caseb = next(
            r for r in _csv.DictReader(f_csv)
            if r["model"] == "SP-Levy-DeepONet" and r["case"] == "CaseB_Bistable_Levy15" and abs(float(r["t"]) - 2.0) < 1e-6
        )

    sp_q = float(row_map["SP-Levy-DeepONet"]["query100_time_s"])
    sp_tl = float(row_map["SP-Levy-DeepONet"]["tail_rel_l2"])
    sp_cb_tl = float(sp_caseb["tail_rel_l2"])
    ax_c.loglog([sp_q], [sp_cb_tl], marker="o", color="white", mec="#0072B2", mew=1.15, ms=4.3, ls="none", zorder=9)

    r_si = row_map["Single-Instance-PINN*"]
    si_q = float(r_si["query100_time_s"])
    si_tl = float(r_si["tail_rel_l2"])
    pts_tl.append((si_q, si_tl))
    ax_c.loglog([si_q], [si_tl], marker="*", color="#D55E00", mec="#000000", mew=0.55, ms=7.2, ls="none", zorder=7)

    px_tl, py_tl = _step_pareto_frontier(pts_tl)
    ax_c.step(np.append(px_tl, 6.0e4), np.append(py_tl, py_tl[-1]), where="post", color="#0072B2", ls="--", lw=0.95, alpha=0.65, zorder=3)

    speedup_val = int(round(si_q / sp_q))
    ax_c.text(2.0, sp_tl * 1.35, f"SP-Levy ({sp_q:.2f} s)", fontsize=5.1, color="#000000", ha="left", va="bottom")
    ax_c.text(140.0, sp_tl * 1.85, f"{speedup_val:,}" + r"$\times$ faster", fontsize=5.0, color="#000000", ha="center", va="bottom")
    ax_c.text(sp_q * 0.62, sp_cb_tl, "Case B", fontsize=4.8, color="#000000", ha="right", va="center")
    ax_c.text(3.2, 2.2e3, "9 baselines", fontsize=4.9, color="#000000", ha="left", va="center")
    ax_c.text(si_q, si_tl * 2.4, "Single*\n(26k s)", fontsize=4.9, color="#000000", ha="center", va="bottom")

    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlim(0.055, 6.5e4)
    ax_c.set_ylim(0.04, 3.0e4)
    ax_c.set_xticks([0.1, 1.0, 10.0, 100.0, 1.0e3, 2.6e4])
    ax_c.set_xticklabels(["0.1", "1", "10", "100", "1k", "26k"])
    ax_c.set_yticks([1e-1, 1e1, 1e3])
    ax_c.xaxis.set_minor_locator(mticker.NullLocator())
    ax_c.yaxis.set_minor_locator(mticker.NullLocator())
    ax_c.set_xlabel("100-query wall-clock time (s, log)")
    ax_c.set_ylabel(r"Tail Rel-$L^2$ $\downarrow$")
    ax_c.set_title("Accuracy\u2013latency Pareto frontier", pad=5, color=pal["black"])
    ax_c.grid(True, which="major", alpha=0.14, lw=0.4)
    fig_utils.add_panel_tag(ax_c, label="(c)", x=-0.16, y=1.10)

    # --- Panel (d): Proposition 1 Three-Regime Tail-Exponent & Tail-Error Plane ---
    ax_d.axvline(7.5, color="#94A3B8", ls=":", lw=0.65, alpha=0.55, zorder=1)
    box_tl_v = float(row_map["Box-Truncated-Log"]["tail_rel_l2"])
    ax_d.axhline(box_tl_v, color="#64748B", ls="--", lw=0.80, alpha=0.60, zorder=2)
    ax_d.text(0.0052, box_tl_v * 1.45, r"Box cutoff ($\hat{\kappa}$ undef., Rel-$L^2=2,876$)", fontsize=4.7, color="#000000", ha="left", va="bottom")

    diag_offsets = {
        "SP-Levy-DeepONet": (0.017, 1.05, "center"),
        "Single-Instance-PINN*": (0.080, 0.36, "left"),
    }
    for key_d, col_d, mk_d, ms_d, short_d in pareto_specs + [("Single-Instance-PINN*", "#D55E00", "*", 7.2, "Single*")]:
        if key_d == "Box-Truncated-Log":
            continue
        r_d = row_map[key_d]
        ek = float(r_d["tail_exp_err"])
        tl_d = float(r_d["tail_rel_l2"])
        is_keep = key_d in ("SP-Levy-DeepONet", "Single-Instance-PINN*")
        ax_d.loglog(
            [ek], [tl_d],
            marker=mk_d,
            color=col_d,
            mec="#000000",
            mew=0.52 if is_keep else 0.35,
            ms=ms_d,
            alpha=1.0 if is_keep else 0.72,
            ls="none",
            zorder=8 if is_keep else 5,
        )
        if key_d in diag_offsets:
            tx_d, ty_d, ha_d = diag_offsets[key_d]
            ax_d.text(tx_d, ty_d, short_d, fontsize=4.9, color="#000000", ha=ha_d, va="center", zorder=9)

    ek_cb = float(sp_caseb["tail_exp_err"])
    ax_d.loglog([ek_cb], [sp_cb_tl], marker="o", color="white", mec="#0072B2", mew=1.15, ms=4.4, ls="none", zorder=9)
    ax_d.text(ek_cb, 0.105, "Case B", fontsize=4.8, color="#000000", ha="center", va="center")
    ax_d.text(0.35, 3.0e4, "Exponent / scale mismatch", fontsize=4.8, color="#000000", ha="center", va="top")
    ax_d.text(24.0, 14.0, "Gaussian\nplunge", fontsize=4.8, color="#000000", ha="center", va="center")
    ax_d.set_xlim(0.004, 70.0)
    ax_d.set_ylim(0.04, 5.0e4)
    ax_d.set_xticks([0.01, 0.1, 1.0, 10.0])
    ax_d.set_xticklabels(["0.01", "0.1", "1", "10"])
    ax_d.set_yticks([1e-1, 1e1, 1e3])
    ax_d.xaxis.set_minor_locator(mticker.NullLocator())
    ax_d.yaxis.set_minor_locator(mticker.NullLocator())
    ax_d.set_xlabel(r"Tail exponent error $|\hat{\kappa}-\kappa|$ $\downarrow$")
    ax_d.set_ylabel(r"Tail Rel-$L^2$ $\downarrow$")
    ax_d.set_title("Proposition 1 diagnostic plane", pad=5, color=pal["black"])
    ax_d.grid(True, which="major", alpha=0.14, lw=0.4)
    fig_utils.add_panel_tag(ax_d, label="(d)", x=-0.16, y=1.10)

    for ax_s in (ax_a, ax_a_r, ax_b, ax_b_r, ax_c, ax_d):
        ax_s.spines["right"].set_visible(False)
        ax_s.spines["top"].set_visible(False)

    leg_handles = [
        Line2D([0], [0], color="#000000", ls=(0, (1.2, 1.5)), lw=1.7, label="PIDE Ref"),
        Line2D([0], [0], color="#1B7837", ls="none", marker="o", mfc="white", mew=0.9, ms=3.5, label="CMS MC"),
        fig_utils.make_line_marker_handle("SP-Levy-DeepONet", "SP-Levy-DeepONet"),
        fig_utils.make_line_marker_handle("Levy-Score-Operator", "Levy-Score-Op."),
        fig_utils.make_line_marker_handle("Adaptive-t-Flow", "Adaptive-t-Flow"),
        fig_utils.make_line_marker_handle("SMM-Operator", "SMM-Operator"),
        fig_utils.make_line_marker_handle("Score-PINN-Operator", "Score-PINN-Op."),
        fig_utils.make_line_marker_handle("Fractional-KRnet", "Fractional-KRnet"),
        fig_utils.make_line_marker_handle("PAPS-GMD", "PAPS-GMD"),
        fig_utils.make_line_marker_handle("Transition-CNF", "Transition-CNF"),
        fig_utils.make_line_marker_handle("Box-Truncated-Log", "Box-Trunc."),
        fig_utils.make_line_marker_handle("Soft-Penalty-DeepONet", "Soft-Pen."),
        fig_utils.make_line_marker_handle("Single-Instance-PINN*", "Single-Inst.*"),
    ]
    fig_utils.add_top_legend(fig, leg_handles, [h.get_label() for h in leg_handles], ncol=5, y=0.992, fontsize=5.8)
    pub_style.save_pub_figure(fig, str(out_dir / "fig5_duffing_baselines_comparison"))
    plt.close(fig)

    print("\n=== Milestone 2A: 10-Method Duffing Summary ===")
    for r in summary_rows:
        print(
            f"{r['model']:22s} | MassViol={r['mass_violation']:.2e} | Neg%={100*r['negativity_rate']:.2f}% "
            f"| TV={r['tv_dist']:.4f} | KL={r['kl_div']:.4f} | TailRelL2={r['tail_rel_l2']:.4f} "
            f"| TailExpErr={r['tail_exp_err']:.3f} | 100Q={r['query100_time_s']:.3f}s"
        )


if __name__ == "__main__":
    main()
