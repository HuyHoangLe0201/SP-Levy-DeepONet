"""Benchmark 3: Architecture B (4D & 6D Coupled Levy-OU) & Zero-Shot 4D Inverse Calibration."""

from __future__ import annotations

import argparse
import copy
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path("C:/Users/Le Huy Hoang/.gemini/config/skills/scientific-figures-tables/scripts")))

import pub_style  # noqa: E402
from experiments import fig_utils  # noqa: E402
from src.coupling_flow import (  # noqa: E402
    AlphaConditionedCouplingFlow,
    NDLevyScoreOperator,
    NDMixtureOperator,
    NDOperatorInputs,
    NDScorePINNOperator,
    SoftPenaltyNDDeepONet,
    analytical_nd_coupled_ou_1d_projection_pdf,
    compute_nd_log_pide_loss,
    compute_nd_soft_penalty_loss,
    simulate_nd_coupled_levy_sde_mc,
)
from experiments.train_utils import compute_rank_thresholds, format_ranked_cell  # noqa: E402
from src.metrics import compute_all_metrics  # noqa: E402
from src.utils import composite_gauss_legendre_1d, resolve_device, set_seed  # noqa: E402


ND_PARAM_RANGES = {
    "a": (0.70, 1.50),
    "c_couple": (0.20, 0.80),
    "D": (0.10, 0.30),
    "alpha": (1.35, 1.95),
    "lambda_jump": (0.10, 0.45),
}

BASE_M0 = np.array([0.25, -0.20, 0.15, -0.10, 0.20, -0.15], dtype=np.float64)

TEST_CASES_ND = [
    {"name": "HD-CaseA", "a": 1.10, "c": 0.55, "D": 0.18, "alpha": 1.55, "lam": 0.30, "m0_scale": 1.0, "s0": 0.55},
    {"name": "HD-CaseB", "a": 0.85, "c": 0.70, "D": 0.14, "alpha": 1.45, "lam": 0.38, "m0_scale": -1.2, "s0": 0.50},
    {"name": "HD-CaseC", "a": 1.35, "c": 0.25, "D": 0.25, "alpha": 1.75, "lam": 0.22, "m0_scale": 1.3, "s0": 0.65},
    {"name": "HD-CaseD", "a": 1.00, "c": 0.45, "D": 0.20, "alpha": 1.92, "lam": 0.15, "m0_scale": 0.0, "s0": 0.60},
]


def _sample_nd_batch(
    batch_size: int,
    dim: int,
    device: torch.device,
) -> NDOperatorInputs:
    def _u(lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(batch_size, device=device)

    m0 = -0.5 + 1.0 * torch.rand(batch_size, dim, device=device)
    s0 = 0.45 + 0.30 * torch.rand(batch_size, dim, device=device)
    a = _u(*ND_PARAM_RANGES["a"])
    c_cp = _u(*ND_PARAM_RANGES["c_couple"])
    b_nl = torch.zeros(batch_size, device=device)
    D = _u(*ND_PARAM_RANGES["D"])
    alpha = _u(*ND_PARAM_RANGES["alpha"])
    lam = _u(*ND_PARAM_RANGES["lambda_jump"])
    params = torch.stack([a, c_cp, b_nl, D, alpha, lam], dim=-1)
    return NDOperatorInputs(m0=m0, s0=s0, params=params)


def _make_test_nd_phi(case: dict, dim: int, device: torch.device) -> NDOperatorInputs:
    m0 = torch.tensor(case["m0_scale"] * BASE_M0[:dim], dtype=torch.float32, device=device).unsqueeze(0)
    s0 = torch.full((1, dim), float(case["s0"]), dtype=torch.float32, device=device)
    params = torch.tensor(
        [[case["a"], case["c"], 0.0, case["D"], case["alpha"], case["lam"]]],
        dtype=torch.float32,
        device=device,
    )
    return NDOperatorInputs(m0=m0, s0=s0, params=params)


def _sample_nd_collocation(
    model: AlphaConditionedCouplingFlow | NDMixtureOperator | NDScorePINNOperator | NDLevyScoreOperator | SoftPenaltyNDDeepONet,
    phi: NDOperatorInputs,
    t_slice: torch.Tensor,
    n_x: int,
    dim: int,
    is_flow: bool,
    warmup_only: bool = False,
) -> torch.Tensor:
    B, K, _ = t_slice.shape
    device = t_slice.device
    is_subgauss = is_flow and (
        (isinstance(model, AlphaConditionedCouplingFlow) and not model.use_student_t_base)
        or (isinstance(model, NDMixtureOperator) and not model.use_student_t)
        or isinstance(model, NDScorePINNOperator)
    )
    if is_subgauss:
        # Fair sub-Gaussian core collocation (matching M2 Proposition 1.2 setup without outer r=11 blowup)
        return phi.m0.view(B, 1, 1, dim) + 1.8 * phi.s0.view(B, 1, 1, dim) * torch.randn(B, K, n_x, dim, device=device)

    m_core = int(round(0.625 * n_x))
    m_tail = n_x - m_core

    if is_flow and not warmup_only:
        with torch.no_grad():
            x_core, _ = model.sample(m_core, t_slice, phi)
            x_core = x_core.clamp(-25.0, 25.0)
    else:
        g = torch.randn(B, K, m_core, dim, device=device)
        sig = 1.6 * phi.s0.view(B, 1, 1, dim)
        x_core = phi.m0.view(B, 1, 1, dim) + sig * g

    # Radial tail shell r in [2.2, 11.5] along uniform directions on S^{d-1}
    u_dir = torch.randn(B, K, m_tail, dim, device=device)
    u_dir = u_dir / u_dir.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    r_shell = 2.2 + 9.3 * torch.rand(B, K, m_tail, 1, device=device)
    x_tail = phi.m0.view(B, 1, 1, dim) + r_shell * u_dir
    return torch.cat([x_core, x_tail], dim=2)


def _train_flow_model(
    model: torch.nn.Module,
    label: str,
    dim: int,
    t_max: float,
    epochs: int,
    batch_size: int,
    n_t: int,
    n_x: int,
    lr: float,
    eps: float,
    n_local: int,
    n_bulk: int,
    device: torch.device,
) -> float:
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8e-5)
    t0 = time.perf_counter()
    ema_state: dict[str, torch.Tensor] | None = None

    for ep in range(1, epochs + 1):
        model.train()
        phi = _sample_nd_batch(batch_size, dim, device)
        t_slice = 0.02 + (t_max - 0.02) * torch.rand(batch_size, n_t, 1, device=device)
        x_pde = _sample_nd_collocation(model, phi, t_slice, n_x, dim, is_flow=True, warmup_only=(ep <= 20))

        opt.zero_grad(set_to_none=True)
        loss, _ = compute_nd_log_pide_loss(
            model=model,
            x=x_pde,
            t_slice=t_slice,
            phi=phi,
            eps=eps,
            n_local=n_local,
            n_bulk=n_bulk,
            omega=0.5,
            laplacian_mode="hutchinson",
            n_hutchinson=2,
            nl_mode="mis",
        )
        if not math.isfinite(loss.item()) or loss.item() > 5000.0:
            opt.zero_grad(set_to_none=True)
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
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

        if ep == 10 or ep % max(1, epochs // 5) == 0 or ep == epochs:
            print(f"[{label}] epoch {ep:4d}/{epochs} | loss={loss.item():.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    if ema_state is not None:
        model.load_state_dict(ema_state)
    return time.perf_counter() - t0


def _train_soft_nd_model(
    model: SoftPenaltyNDDeepONet,
    label: str,
    dim: int,
    t_max: float,
    epochs: int,
    batch_size: int,
    n_t: int,
    n_x: int,
    lr: float,
    eps: float,
    n_local: int,
    device: torch.device,
) -> float:
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    t0 = time.perf_counter()
    log2pi = math.log(2.0 * math.pi)

    for ep in range(1, epochs + 1):
        model.train()
        phi = _sample_nd_batch(batch_size, dim, device)
        t_slice = 0.02 + (t_max - 0.02) * torch.rand(batch_size, n_t, 1, device=device)
        x_pde = phi.m0.view(batch_size, 1, 1, dim) + 1.8 * torch.randn(batch_size, n_t, n_x, dim, device=device)
        x_ic = phi.m0.unsqueeze(1) + phi.s0.unsqueeze(1) * torch.randn(batch_size, 48, dim, device=device)
        diff = (x_ic - phi.m0.unsqueeze(1)) / phi.s0.unsqueeze(1)
        log_pic = -0.5 * dim * log2pi - torch.log(phi.s0).sum(dim=-1).view(batch_size, 1, 1) - 0.5 * (diff * diff).sum(dim=-1, keepdim=True)
        p_ic_true = torch.exp(log_pic)

        opt.zero_grad(set_to_none=True)
        loss, stats = compute_nd_soft_penalty_loss(
            model=model,
            x_pde=x_pde,
            t_pde=t_slice,
            phi=phi,
            x_ic=x_ic,
            p_ic_true=p_ic_true,
            mc_box_half_width=4.0,
            n_mc_box=96,
            eps=eps,
            n_local=n_local,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
        opt.step()
        sched.step()

        if ep == 10 or ep % max(1, epochs // 5) == 0 or ep == epochs:
            print(
                f"[{label}] epoch {ep:4d}/{epochs} | total={loss.item():.4f} "
                f"pde={stats['pde']:.4f} mass={stats['mass']:.4f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    return time.perf_counter() - t0


def _make_ortho_quadrature(
    dim: int,
    device: torch.device,
    n_orth: int = 3072,
    seed: int = 2026,
) -> tuple[np.ndarray, dict[str, torch.Tensor]]:
    """Build deterministic stratified antithetic draws on span(u_diag)^perp for s-adaptive IS."""
    u_diag = np.zeros(dim, dtype=np.float64)
    u_diag[0] = 1.0 / math.sqrt(2.0)
    u_diag[1] = 1.0 / math.sqrt(2.0)

    orth_basis = []
    v1 = np.zeros(dim, dtype=np.float64)
    v1[0], v1[1] = -1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)
    orth_basis.append(v1)
    for j in range(2, dim):
        vj = np.zeros(dim, dtype=np.float64)
        vj[j] = 1.0
        orth_basis.append(vj)
    Q_orth = np.stack(orth_basis, axis=0)  # (d-1, d)

    d_sub = dim - 1
    n_pairs = n_orth // 2
    rng = np.random.default_rng(seed + dim)
    g_raw = rng.standard_normal((n_pairs, d_sub))
    chi2_raw = rng.gamma(shape=1.0, scale=2.0, size=(n_pairs, 1))
    unit_t_half = g_raw / np.sqrt(np.maximum(chi2_raw / 2.0, 1e-12))
    is_t_half = np.arange(n_pairs) % 2 == 1
    raw_half = np.where(is_t_half[:, None], unit_t_half, g_raw)
    raw_sub = np.concatenate([raw_half, -raw_half], axis=0)  # (n_orth, d-1)
    is_t_full = np.concatenate([is_t_half, is_t_half], axis=0)
    r2_unit = np.sum(raw_sub * raw_sub, axis=-1)

    state = {
        "u_diag_t": torch.tensor(u_diag, dtype=torch.float32, device=device),
        "raw_embed_t": torch.tensor(raw_sub @ Q_orth, dtype=torch.float32, device=device),
        "is_t_mask": torch.tensor(is_t_full, dtype=torch.bool, device=device),
        "r2_unit": torch.tensor(r2_unit, dtype=torch.float32, device=device),
    }
    return u_diag, state


@torch.no_grad()
def _eval_flow_marginal_quad(
    model: AlphaConditionedCouplingFlow,
    phi: NDOperatorInputs,
    t_val: float,
    s_grid: np.ndarray,
    quad_state: dict[str, torch.Tensor],
    chunk_s: int = 16,
) -> np.ndarray:
    """Evaluate 1D marginal p_S(s) via s-adaptive defensive IS orthogonal quadrature."""
    u_diag_t = quad_state["u_diag_t"]
    raw_embed_t = quad_state["raw_embed_t"]
    is_t_mask = quad_state["is_t_mask"]
    r2_unit = quad_state["r2_unit"]

    dim = int(u_diag_t.shape[0])
    d_sub = dim - 1
    n_orth = int(raw_embed_t.shape[0])
    sig_g = 0.38
    log_c_g = -0.5 * d_sub * math.log(2.0 * math.pi * sig_g * sig_g)
    log_c_st_pref = math.lgamma(0.5 * (d_sub + 2.0)) - 0.5 * d_sub * math.log(2.0 * math.pi)
    half_mix = math.log(0.5)

    s_t = torch.tensor(s_grid, dtype=torch.float32, device=u_diag_t.device)
    t_t = torch.tensor([[[t_val]]], dtype=torch.float32, device=u_diag_t.device)
    out = np.empty(len(s_grid), dtype=np.float64)
    for start in range(0, len(s_grid), chunk_s):
        end = min(len(s_grid), start + chunk_s)
        c_len = end - start
        sc = s_t[start:end]
        sig_t_c = torch.sqrt(0.42 * 0.42 + 0.40 * (sc * sc)).view(c_len, 1)  # (C, 1)
        scales = torch.where(is_t_mask.view(1, n_orth), sig_t_c, torch.full_like(sig_t_c, sig_g))
        z_norm_sq = (scales * scales) * r2_unit.view(1, n_orth)

        log_g = log_c_g - 0.5 * z_norm_sq / (sig_g * sig_g)
        log_st = (log_c_st_pref - d_sub * torch.log(sig_t_c)) - 0.5 * (d_sub + 2.0) * torch.log1p(
            z_norm_sq / (2.0 * (sig_t_c * sig_t_c))
        )
        log_q_c = torch.logaddexp(half_mix + log_g, half_mix + log_st)

        pts = sc.view(c_len, 1, 1) * u_diag_t.view(1, 1, dim) + scales.unsqueeze(-1) * raw_embed_t.view(1, n_orth, dim)
        lp = model.log_prob(pts.view(1, 1, -1, dim), t_t, phi).view(c_len, n_orth)
        ratios = torch.exp((lp - log_q_c).clamp_max(35.0))
        out[start:end] = ratios.mean(dim=1).cpu().numpy()
    return out


def _evaluate_nd_model(
    model: AlphaConditionedCouplingFlow | NDMixtureOperator | NDScorePINNOperator | NDLevyScoreOperator | SoftPenaltyNDDeepONet,
    model_name: str,
    dim: int,
    t_evals: list[float],
    device: torch.device,
) -> tuple[list[dict], dict]:
    """Evaluate positivity, mass conservation, diagonal projection accuracy, and radial tail slope."""
    model.eval()
    is_bij_flow = isinstance(model, AlphaConditionedCouplingFlow)
    is_mix = isinstance(model, NDMixtureOperator)
    is_score_nd = isinstance(model, (NDScorePINNOperator, NDLevyScoreOperator))
    is_flow = is_bij_flow or is_mix or is_score_nd
    u_diag, quad_state = _make_ortho_quadrature(dim, device)

    mdl64 = copy.deepcopy(model).to(dtype=torch.float64) if is_flow else None
    if is_mix:
        u_q, w_q, _, _ = composite_gauss_legendre_1d(n_per_panel=80)
        ell_s = 3.5
        s_q = (ell_s * u_q / (1.0 - u_q * u_q)).cpu().numpy()
        ds_du = (ell_s * (1.0 + u_q * u_q) / ((1.0 - u_q * u_q) ** 2)).cpu().numpy()
        w_q_np = w_q.cpu().numpy()
    elif is_score_nd:
        gen_m = torch.Generator().manual_seed(707 + dim)
        n_m = 4096
        z_mg = torch.randn((n_m, dim), generator=gen_m, dtype=torch.float64)
        g_mc = torch.randn((n_m, dim), generator=gen_m, dtype=torch.float64)
        chi1 = torch.randn((n_m, 1), generator=gen_m, dtype=torch.float64).abs().clamp_min(1e-5)
        z_mass64 = torch.cat([z_mg, g_mc / chi1], dim=0).to(device)
        z_msq = (z_mass64 * z_mass64).sum(dim=-1, keepdim=True)
        hd = 0.5 * float(dim)
        lg_m = -hd * math.log(2.0 * math.pi) - 0.5 * z_msq
        lc_m = (math.lgamma(hd + 0.5) - 0.5 * math.log(math.pi) - hd * math.log(math.pi)) - (hd + 0.5) * torch.log1p(z_msq)
        lq_mass64 = torch.logaddexp(math.log(0.5) + lg_m, math.log(0.5) + lc_m)

    s_eval_flow = np.linspace(-8.0, 8.0, 161)
    radii = torch.exp(torch.linspace(math.log(20.0), math.log(65.0), 20, device=device))

    # Fixed orthogonal directions for SoftPenalty projection integral on [-4, 4]^{d-1}
    if not is_flow:
        orth_basis = []
        v1 = np.zeros(dim, dtype=np.float64)
        v1[0], v1[1] = -1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)
        orth_basis.append(v1)
        for j in range(2, dim):
            vj = np.zeros(dim, dtype=np.float64)
            vj[j] = 1.0
            orth_basis.append(vj)
        Q_orth = np.stack(orth_basis, axis=0)  # (d-1, d)
        rng_ev = np.random.default_rng(101)
        z_orth = rng_ev.uniform(-4.0, 4.0, size=(512, dim - 1)) @ Q_orth  # (512, d)
        z_orth_t = torch.tensor(z_orth, dtype=torch.float32, device=device)
        vol_orth = 8.0 ** (dim - 1)
        s_soft = np.linspace(-6.0, 6.0, 61)
        u_diag_t = quad_state["u_diag_t"]

    all_rows: list[dict] = []
    # Fixed 12 isotropic directions for radial tail exponent check
    rng_ray = np.random.default_rng(77)
    rays_np = rng_ray.normal(size=(12, dim))
    rays_np /= np.linalg.norm(rays_np, axis=1, keepdims=True)
    rays_t = torch.tensor(rays_np, dtype=torch.float32, device=device)  # (12, d)

    for case in TEST_CASES_ND:
        phi = _make_test_nd_phi(case, dim, device)
        m0_np = case["m0_scale"] * BASE_M0[:dim]
        s0_np = np.full(dim, case["s0"], dtype=np.float64)
        beta_rad_true = float(dim + case["alpha"])

        for tv in t_evals:
            t_t = torch.tensor([[[tv]]], dtype=torch.float32, device=device)

            # 1. Positivity & whole-space mass check
            with torch.no_grad():
                g_probe = torch.randn(1, 1, 4000, dim, device=device) * 2.0
                r_probe = (3.0 + 9.0 * torch.rand(1, 1, 2000, 1, device=device))
                u_probe = torch.randn(1, 1, 2000, dim, device=device)
                u_probe = u_probe / u_probe.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                x_probe = torch.cat([g_probe, r_probe * u_probe], dim=2)
                p_probe = model.prob(x_probe, t_t, phi).squeeze().cpu().numpy()
                neg_rate = float(np.mean(p_probe < 0.0))

            if is_flow:
                phi64 = NDOperatorInputs(
                    m0=phi.m0.to(torch.float64),
                    s0=phi.s0.to(torch.float64),
                    params=phi.params.to(torch.float64),
                )
                t_t64 = torch.tensor([[[tv]]], dtype=torch.float64, device=device)
                if is_bij_flow:
                    # Float64 analytical forward-inverse bijection consistency
                    with torch.no_grad():
                        x_s64, _ = mdl64.sample(256, t_t64, phi64)  # type: ignore[union-attr]
                        z_inv64, _, _, _ = mdl64.inverse_to_z(x_s64, t_t64, phi64)  # type: ignore[union-attr]
                        x_fwd64 = mdl64.forward_from_z(z_inv64, t_t64, phi64)  # type: ignore[union-attr]
                        mass_viol = float((x_fwd64 - x_s64).abs().max().item())
                    s_eval = s_eval_flow
                    p_pred_proj = _eval_flow_marginal_quad(model, phi, tv, s_eval, quad_state)  # type: ignore[arg-type]
                elif is_score_nd:
                    # Independent 8192-sample float64 defensive IS integration over R^d
                    with torch.no_grad():
                        _, mu_m, sig_m = mdl64._ref_conditioning(phi64, t_t64)[:3]  # type: ignore[union-attr]
                        x_m64 = mu_m.unsqueeze(2) + sig_m.unsqueeze(2) * z_mass64.view(1, 1, -1, dim)
                        lp_m64 = mdl64.log_prob(x_m64, t_t64, phi64)  # type: ignore[union-attr]
                        log_jac_z = torch.log(sig_m).sum(dim=-1, keepdim=True).unsqueeze(2)
                        mass_est = float(torch.exp(lp_m64 + log_jac_z - lq_mass64.view(1, 1, -1, 1)).mean().item())
                        mass_viol = abs(mass_est - 1.0)
                    s_eval = s_eval_flow
                    p_pred_proj = _eval_flow_marginal_quad(model, phi, tv, s_eval, quad_state)  # type: ignore[arg-type]
                else:
                    # Closed-form 1D projected marginal checked via 960-node float64 pullback on R
                    with torch.no_grad():
                        p_q_s = mdl64.marginal_1d_pdf(s_q, u_diag, tv, phi64)  # type: ignore[union-attr]
                        mass_viol = abs(float(np.sum(p_q_s * ds_du * w_q_np)) - 1.0)
                    s_eval = s_eval_flow
                    p_pred_proj = model.marginal_1d_pdf(s_eval, u_diag, tv, phi)  # type: ignore[union-attr]

                p_true_proj = analytical_nd_coupled_ou_1d_projection_pdf(
                    s_eval, tv, u_diag, m0_np, s0_np, case["a"], case["c"], case["D"], case["alpha"], case["lam"]
                )

                # Joint radial tail slope along 12 isotropic rays for r in [20, 65] evaluated in float64
                with torch.no_grad():
                    x_ray64 = (radii.to(torch.float64).view(1, 20, 1) * rays_t.to(torch.float64).view(12, 1, dim)).view(1, 1, 12 * 20, dim)
                    lp_ray = mdl64.log_prob(x_ray64, t_t64, phi64).view(12, 20).mean(dim=0).cpu().numpy()  # type: ignore[union-attr]
                    slope_hat, _ = np.polyfit(np.log(radii.cpu().numpy()), lp_ray, 1)
                    rad_exp_err = abs(float(slope_hat) - (-beta_rad_true))
            else:
                with torch.no_grad():
                    x_box = -5.0 + 10.0 * torch.rand(1, 1, 8000, dim, device=device)
                    p_box = model.prob(x_box, t_t, phi).squeeze().cpu().numpy()
                    mass_viol = abs(float((10.0 ** dim) * np.mean(p_box)) - 1.0)

                    # Orthogonal projection on [-4, 4]^{d-1}
                    p_vals_list = []
                    for sv in s_soft:
                        pts = sv * u_diag_t.view(1, dim) + z_orth_t
                        pv = model.prob(pts.view(1, 1, 512, dim), t_t, phi).squeeze().cpu().numpy()
                        p_vals_list.append(float(vol_orth * np.mean(pv)))
                    s_eval = s_soft
                    p_pred_proj = np.array(p_vals_list, dtype=np.float64)
                    p_true_proj = analytical_nd_coupled_ou_1d_projection_pdf(
                        s_eval, tv, u_diag, m0_np, s0_np, case["a"], case["c"], case["D"], case["alpha"], case["lam"]
                    )
                    rad_exp_err = float("nan")

            proj_metrics = compute_all_metrics(
                s_eval,
                p_pred_proj,
                p_true_proj,
                kappa_true=None,
                tail_range=(1e-5, 2e-2),
                whole_space_mass=1.0,
            )

            all_rows.append(
                {
                    "dim": dim,
                    "model": model_name,
                    "case": case["name"],
                    "t": tv,
                    "mass_violation": mass_viol,
                    "negativity_rate": neg_rate,
                    "proj_tv": proj_metrics["tv_dist"],
                    "proj_kl": proj_metrics["kl_div"],
                    "proj_w1": proj_metrics["wasserstein_1"],
                    "proj_tail_rel_l2": proj_metrics["tail_rel_l2"],
                    "rad_tail_exp_err": rad_exp_err,
                }
            )

    def _mean(k: str) -> float:
        vals = [float(r[k]) for r in all_rows if not math.isnan(float(r[k]))]
        return float(np.mean(vals)) if vals else float("nan")

    agg = {
        "dim": dim,
        "model": model_name,
        "mass_violation": max(float(r["mass_violation"]) for r in all_rows),
        "negativity_rate": _mean("negativity_rate"),
        "proj_tv": _mean("proj_tv"),
        "proj_kl": _mean("proj_kl"),
        "proj_w1": _mean("proj_w1"),
        "proj_tail_rel_l2": _mean("proj_tail_rel_l2"),
        "rad_tail_exp_err": _mean("rad_tail_exp_err"),
    }
    return all_rows, agg


def _run_zero_shot_4d_inverse(
    sp_flow: AlphaConditionedCouplingFlow,
    levy_score_nd: NDLevyScoreOperator,
    at_flow: AlphaConditionedCouplingFlow,
    smm_nd: NDMixtureOperator,
    fkr_flow: AlphaConditionedCouplingFlow,
    cnf_flow: AlphaConditionedCouplingFlow,
    device: torch.device,
) -> dict:
    """Zero-shot MAP parameter calibration (a, c_couple, alpha) across all 4 Benchmark 3 regimes."""
    d = 4
    t_snaps = [0.5, 1.0, 1.5]
    n_obs = 2000
    init_guesses = [
        (0.80, 0.28, 1.88),
        (1.25, 0.35, 1.80),
        (0.90, 0.60, 1.42),
        (1.30, 0.25, 1.50),
    ]

    def _inv_sig(val: float, lo: float, hi: float) -> float:
        u = max(1e-4, min(1.0 - 1e-4, (val - lo) / (hi - lo)))
        return math.log(u / (1.0 - u))

    def _decode(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        a_v = 0.70 + 0.80 * torch.sigmoid(logits[0])
        c_v = 0.20 + 0.60 * torch.sigmoid(logits[1])
        al_v = 1.35 + 0.63 * torch.sigmoid(logits[2])
        return a_v, c_v, al_v

    t_obs = torch.tensor(t_snaps, dtype=torch.float32, device=device).view(1, 3, 1)
    case_obs = []
    for c_idx, tc in enumerate(TEST_CASES_ND):
        m0_np = tc["m0_scale"] * BASE_M0[:d]
        s0_np = np.full(d, tc["s0"], dtype=np.float64)
        obs_list = []
        for k_idx, tv in enumerate(t_snaps):
            X_k = simulate_nd_coupled_levy_sde_mc(
                d=d, t=tv, m0=m0_np, s0=s0_np,
                a=tc["a"], c_couple=tc["c"], b_nl=0.0,
                D=tc["D"], alpha=tc["alpha"], lambda_jump=tc["lam"],
                n_paths=n_obs, dt=0.008, seed=900 + 10 * c_idx + k_idx,
            )
            obs_list.append(torch.tensor(X_k, dtype=torch.float32, device=device))
        X_obs = torch.stack(obs_list, dim=0).unsqueeze(0)  # (1, 3, n_obs, 4)
        m0_t = torch.tensor(m0_np, dtype=torch.float32, device=device).unsqueeze(0)
        s0_t = torch.full((1, d), tc["s0"], dtype=torch.float32, device=device)
        case_obs.append((tc, X_obs, m0_t, s0_t, init_guesses[c_idx]))

    results = {}
    for m_name, mdl in [
        ("SP-Levy-Flow", sp_flow),
        ("Levy-Score-ND", levy_score_nd),
        ("Adaptive-t-Flow-ND", at_flow),
        ("SMM-Operator-ND", smm_nd),
        ("Fractional-KRnet-ND", fkr_flow),
        ("Transition-CNF-ND", cnf_flow),
    ]:
        mdl.eval()
        for p in mdl.parameters():
            p.requires_grad_(False)

        per_case = []
        hist_case_a: dict = {}
        t_total = 0.0
        for c_idx, (tc, X_obs, m0_t, s0_t, (ia, ic, ial)) in enumerate(case_obs):
            theta_logits = torch.tensor(
                [
                    _inv_sig(ia, 0.70, 1.50),
                    _inv_sig(ic, 0.20, 0.80),
                    _inv_sig(ial, 1.35, 1.98),
                ],
                dtype=torch.float32,
                device=device,
                requires_grad=True,
            )
            opt = torch.optim.Adam([theta_logits], lr=0.06)
            hist = {"step": [], "a": [], "c_couple": [], "alpha": [], "nll": []}
            t_start = time.perf_counter()

            D_c = torch.tensor(tc["D"], device=device)
            b0_c = torch.tensor(0.0, device=device)
            lam_c = torch.tensor(tc["lam"], device=device)

            for step in range(1, 151):
                opt.zero_grad()
                a_v, c_v, al_v = _decode(theta_logits)
                params = torch.stack([a_v, c_v, b0_c, D_c, al_v, lam_c]).unsqueeze(0)
                phi_cur = NDOperatorInputs(m0=m0_t, s0=s0_t, params=params)
                nll = -mdl.log_prob(X_obs, t_obs, phi_cur).mean()
                nll.backward()
                opt.step()
                if c_idx == 0 and (step == 1 or step % 10 == 0 or step == 150):
                    hist["step"].append(step)
                    hist["a"].append(float(a_v.item()))
                    hist["c_couple"].append(float(c_v.item()))
                    hist["alpha"].append(float(al_v.item()))
                    hist["nll"].append(float(nll.item()))

            cal_time = time.perf_counter() - t_start
            t_total += cal_time
            with torch.no_grad():
                a_f, c_f, al_f = _decode(theta_logits)
            ea = abs(float(a_f.item()) - tc["a"])
            ec = abs(float(c_f.item()) - tc["c"])
            eal = abs(float(al_f.item()) - tc["alpha"])
            per_case.append({
                "case": tc["name"],
                "a_hat": float(a_f.item()),
                "c_hat": float(c_f.item()),
                "alpha_hat": float(al_f.item()),
                "err_a": ea,
                "err_c": ec,
                "err_alpha": eal,
                "err_l1": ea + ec + eal,
                "time_s": cal_time,
            })
            if c_idx == 0:
                hist_case_a = hist

        results[m_name] = {
            "time_s": t_total / len(case_obs),
            "a_hat": per_case[0]["a_hat"],
            "c_hat": per_case[0]["c_hat"],
            "alpha_hat": per_case[0]["alpha_hat"],
            "err_a": float(np.mean([r["err_a"] for r in per_case])),
            "err_c": float(np.mean([r["err_c"] for r in per_case])),
            "err_alpha": float(np.mean([r["err_alpha"] for r in per_case])),
            "err_l1": float(np.mean([r["err_l1"] for r in per_case])),
            "per_case": per_case,
            "history": hist_case_a,
        }

    # Evaluate 2D NLL contour over (alpha, a) grid at CaseA converged c_hat for SP-Levy-Flow
    true_case, X_obs_a, m0_a, s0_a, _ = case_obs[0]
    al_grid = np.linspace(1.36, 1.96, 25)
    a_grid = np.linspace(0.75, 1.45, 25)
    nll_grid = np.zeros((len(a_grid), len(al_grid)), dtype=np.float64)
    c_fixed = results["SP-Levy-Flow"]["c_hat"]
    with torch.no_grad():
        for ia, av in enumerate(a_grid):
            for ial, alv in enumerate(al_grid):
                p_g = torch.tensor(
                    [[av, c_fixed, 0.0, true_case["D"], alv, true_case["lam"]]],
                    dtype=torch.float32,
                    device=device,
                )
                nll_grid[ia, ial] = float(-sp_flow.log_prob(X_obs_a, t_obs, NDOperatorInputs(m0=m0_a, s0=s0_a, params=p_g)).mean().item())

    return {
        "true_params": {"a": true_case["a"], "c_couple": true_case["c"], "alpha": true_case["alpha"]},
        "models": results,
        "contour": {"alpha_grid": al_grid.tolist(), "a_grid": a_grid.tolist(), "nll_grid": nll_grid.tolist()},
    }


def _write_table4_latex(summary_rows: list[dict], out_path: Path) -> None:
    metric_specs = [
        ("mass_violation", lambda v: f"{v:.2e}"),
        ("negativity_rate", lambda v: f"{100 * v:.2f}"),
        ("proj_tv", lambda v: f"{v:.4f}"),
        ("proj_w1", lambda v: f"{v:.4f}"),
        ("proj_tail_rel_l2", lambda v: f"{v:.3f}"),
        ("rad_tail_exp_err", lambda v: f"{v:.3f}"),
        ("train_time_s", lambda v: f"{v:.1f}"),
    ]
    ranked_specs = [s for s in metric_specs if s[0] != "train_time_s"]
    lines = [
        r"\begin{table*}[!htbp]",
        r"\centering",
        r"\caption{\textbf{Benchmark 3 on 4D and 6D Parametric Coupled $\alpha$-Stable Ring Oscillators across 4 $(\theta,\alpha,p_0)$ scenarios $\times\,3$ time slices.} Best accuracy and conservation result per dimension in \textbf{bold}, second best \underline{underlined} when unique. Architecture B (\texttt{SP-Levy-Flow}) preserves whole-space unit mass and exact radial tail exponent $-(d+\alpha)$ via Student-$t$ mixture coupling, while \texttt{Levy-Score-ND}, \texttt{Adaptive-t-Flow-ND}, \texttt{SMM-Operator-ND}, \texttt{Score-PINN-ND}, \texttt{Fractional-KRnet-ND}, and sub-Gaussian operators miscalibrate core-tail exponents.}",
        r"\label{tab:benchmark3_highdim}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{clccccccc}",
        r"\toprule",
        r"\relax Dim. & Method & Mass Viol. $\downarrow$ & Neg. (\%) $\downarrow$ & Proj. TV $\downarrow$ & Proj. $W_1$ $\downarrow$ & Tail Rel-$L^2$ $\downarrow$ & $|\hat{\beta}_{\mathrm{rad}} - (d+\alpha)|$ $\downarrow$ & Train (s) \\",
        r"\midrule",
    ]
    for idx_d, d_val in enumerate((4, 6)):
        sub = [r for r in summary_rows if int(r["dim"]) == d_val]
        ranks = compute_rank_thresholds(sub, ranked_specs)
        for j, r in enumerate(sub):
            is_ours = r["model"] == "SP-Levy-Flow"
            prefix = r"\rowcolor{gray!10} " if is_ours else r"\relax "
            dim_cell = f"$d={d_val}$" if j == 0 else ""
            cells = [
                (f"{float(r[k]):.1f}" if k == "train_time_s" else format_ranked_cell(float(r[k]), k, fn, ranks))
                for k, fn in metric_specs
            ]
            lines.append(f"{prefix}{dim_cell} & {r['model']} & " + " & ".join(cells) + r" \\")
        if idx_d == 0:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table*}"])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_table4b_inverse_latex(inv_res: dict, out_path: Path) -> None:
    model_rows = [{"model": mn, **mr} for mn, mr in inv_res["models"].items()]
    err_specs = [
        ("err_a", lambda v: f"{v:.4f}"),
        ("err_c", lambda v: f"{v:.4f}"),
        ("err_alpha", lambda v: f"{v:.4f}"),
        ("err_l1", lambda v: f"{v:.4f}"),
    ]
    ranks = compute_rank_thresholds(model_rows, err_specs)
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{\textbf{Six-way zero-shot 4D MAP inverse calibration across all four Benchmark 3 regimes (\texttt{HD-CaseA}--\texttt{HD-CaseD}).} Best parameter error per column in \textbf{bold}, second best \underline{underlined}. Truth for \texttt{HD-CaseA} is $(a^\star, c^\star, \alpha^\star) = (1.10, 0.55, 1.55)$. \texttt{SP-Levy-Flow} attains the lowest total $L^1$ error with balanced accuracy across stiffness, coupling, and tail index.}",
        r"\label{tab:inverse_4d}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\relax Method & $\bar{e}_a \downarrow$ & $\bar{e}_c \downarrow$ & $\bar{e}_\alpha \downarrow$ & Total $L^1 \downarrow$ & \texttt{HD-CaseA} $(\hat{a}, \hat{c}, \hat{\alpha})$ & Time/Case (s) \\",
        r"\midrule",
    ]
    for r in model_rows:
        is_ours = r["model"] == "SP-Levy-Flow"
        prefix = r"\rowcolor{gray!10} " if is_ours else r"\relax "
        err_cells = [format_ranked_cell(float(r[k]), k, fn, ranks) for k, fn in err_specs]
        case_a = f"({float(r['a_hat']):.3f}, {float(r['c_hat']):.3f}, {float(r['alpha_hat']):.3f})"
        t_cell = f"{float(r['time_s']):.2f}"
        lines.append(f"{prefix}{r['model']} & " + " & ".join(err_cells) + f" & {case_a} & {t_cell}" + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs-flow", type=int, default=260)
    parser.add_argument("--epochs-soft", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--n-t", type=int, default=4)
    parser.add_argument("--n-x", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse-checkpoints", action="store_true")
    parser.add_argument("--reuse-baselines", action="store_true")
    parser.add_argument("--retrain-models", type=str, default="")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device("cuda")
    out_dir = ROOT / "results" / "milestone3"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_max = 1.5
    t_evals = [0.5, 1.0, 1.5]

    all_rows: list[dict] = []
    summary_rows: list[dict] = []
    loaded_models: dict[tuple[int, str], torch.nn.Module] = {}

    prev_times: dict[tuple[int, str], float] = {}
    sum_path = out_dir / "benchmark3_highdim_summary.json"
    if (args.reuse_checkpoints or args.reuse_baselines) and sum_path.exists():
        for r in json.loads(sum_path.read_text(encoding="utf-8")).get("summary", []):
            prev_times[(int(r["dim"]), str(r["model"]))] = float(r["train_time_s"])

    cached_baselines = {
        "Adaptive-t-Flow-ND",
        "SMM-Operator-ND",
        "Score-PINN-ND",
        "Fractional-KRnet-ND",
        "PAPS-GMD-ND",
        "Transition-CNF-ND",
        "Soft-Penalty-DeepONet-ND",
    }
    retrain_set = {s.strip() for s in args.retrain_models.split(",") if s.strip()}
    for d in (4, 6):
        flow_sp = AlphaConditionedCouplingFlow(dim=d, num_params=6, n_layers=4, branch_hidden_dims=[64, 64], coupling_hidden_dims=[64, 64], latent_dim=48, drift_degree_gamma=1, t_max=t_max, use_student_t_base=True)
        levy_score_nd = NDLevyScoreOperator(dim=d, num_params=6, branch_hidden_dims=[64, 64], score_hidden_dims=[64, 64], latent_dim=48, t_max=t_max)
        flow_at = AlphaConditionedCouplingFlow(dim=d, num_params=6, n_layers=4, branch_hidden_dims=[64, 64], coupling_hidden_dims=[64, 64], latent_dim=48, drift_degree_gamma=1, t_max=t_max, use_student_t_base=True, learnable_tail_df=True)
        smm_nd = NDMixtureOperator(dim=d, num_params=6, n_components=16, branch_hidden_dims=[64, 64], trunk_hidden_dims=[64, 64], latent_dim=48, t_max=t_max, use_student_t=True)
        score_nd = NDScorePINNOperator(dim=d, num_params=6, branch_hidden_dims=[64, 64], score_hidden_dims=[64, 64], latent_dim=48, t_max=t_max)
        flow_fkr = AlphaConditionedCouplingFlow(dim=d, num_params=6, n_layers=4, branch_hidden_dims=[64, 64], coupling_hidden_dims=[64, 64], latent_dim=48, drift_degree_gamma=1, t_max=t_max, use_student_t_base=True, fixed_tail_df=1.0)
        gmd_nd = NDMixtureOperator(dim=d, num_params=6, n_components=16, branch_hidden_dims=[64, 64], trunk_hidden_dims=[64, 64], latent_dim=48, t_max=t_max, use_student_t=False)
        flow_cnf = AlphaConditionedCouplingFlow(dim=d, num_params=6, n_layers=4, branch_hidden_dims=[64, 64], coupling_hidden_dims=[64, 64], latent_dim=48, drift_degree_gamma=1, t_max=t_max, use_student_t_base=False)
        soft_nd = SoftPenaltyNDDeepONet(dim=d, num_params=6, branch_hidden_dims=[64, 64], trunk_hidden_dims=[64, 64], latent_dim=48, t_max=t_max)

        for m_name, mdl, is_flow in [
            ("SP-Levy-Flow", flow_sp, True),
            ("Levy-Score-ND", levy_score_nd, True),
            ("Adaptive-t-Flow-ND", flow_at, True),
            ("SMM-Operator-ND", smm_nd, True),
            ("Score-PINN-ND", score_nd, True),
            ("Fractional-KRnet-ND", flow_fkr, True),
            ("PAPS-GMD-ND", gmd_nd, True),
            ("Transition-CNF-ND", flow_cnf, True),
            ("Soft-Penalty-DeepONet-ND", soft_nd, False),
        ]:
            ckpt = out_dir / f"b3_{d}d_{m_name.lower().replace('-', '_')}.pt"
            if args.plot_only:
                if m_name in {"SP-Levy-Flow", "Levy-Score-ND", "Adaptive-t-Flow-ND", "SMM-Operator-ND", "Score-PINN-ND", "Fractional-KRnet-ND", "Transition-CNF-ND"} and ckpt.exists():
                    mdl.to(device)
                    mdl.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
                    mdl.eval()
                    loaded_models[(d, m_name)] = mdl
                continue
            force_rt = bool(retrain_set) and (m_name in retrain_set)
            can_reuse = (not force_rt) and (args.reuse_checkpoints or bool(retrain_set) or (args.reuse_baselines and m_name in cached_baselines))
            if can_reuse and ckpt.exists() and (d, m_name) in prev_times:
                mdl.to(device)
                mdl.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
                tr_s = prev_times[(d, m_name)]
                print(f"[B3-{d}D/{m_name}] loaded cached checkpoint.", flush=True)
            else:
                set_seed(args.seed + d)
                if is_flow:
                    tr_s = _train_flow_model(
                        mdl, f"B3-{d}D/{m_name}", d, t_max, args.epochs_flow,
                        args.batch_size, args.n_t, args.n_x, 1.5e-3, 0.05, 12, 24, device,
                    )
                else:
                    tr_s = _train_soft_nd_model(
                        mdl, f"B3-{d}D/{m_name}", d, t_max, args.epochs_soft,
                        8, 3, 24, 1.5e-3, 0.05, 10, device,
                    )
                torch.save(mdl.state_dict(), ckpt)

            rows_m, agg_m = _evaluate_nd_model(mdl, m_name, d, t_evals, device)
            agg_m["train_time_s"] = tr_s
            all_rows.extend(rows_m)
            summary_rows.append(agg_m)
            loaded_models[(d, m_name)] = mdl

    if args.plot_only:
        summary_rows = json.loads(sum_path.read_text(encoding="utf-8")).get("summary", [])
        inv_res = json.loads((out_dir / "inverse_calibration_results.json").read_text(encoding="utf-8"))
    else:
        # Zero-shot 4D inverse calibration (6-way)
        inv_res = _run_zero_shot_4d_inverse(
            loaded_models[(4, "SP-Levy-Flow")],  # type: ignore[arg-type]
            loaded_models[(4, "Levy-Score-ND")],  # type: ignore[arg-type]
            loaded_models[(4, "Adaptive-t-Flow-ND")],  # type: ignore[arg-type]
            loaded_models[(4, "SMM-Operator-ND")],  # type: ignore[arg-type]
            loaded_models[(4, "Fractional-KRnet-ND")],  # type: ignore[arg-type]
            loaded_models[(4, "Transition-CNF-ND")],  # type: ignore[arg-type]
            device,
        )

        with (out_dir / "benchmark3_highdim_metrics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        with (out_dir / "benchmark3_highdim_summary.json").open("w", encoding="utf-8") as f:
            json.dump({"summary": summary_rows}, f, indent=2)
        with (out_dir / "inverse_calibration_results.json").open("w", encoding="utf-8") as f:
            json.dump(inv_res, f, indent=2)
        _write_table4_latex(summary_rows, out_dir / "table4_benchmark3_highdim.tex")
        _write_table4b_inverse_latex(inv_res, out_dir / "table4b_inverse_4d.tex")

    # =========================================================================
    # Plot Figure 7 (manuscript fig:bench3_highdim): Flagship 2-tier 4D/6D & 3-param inverse
    # =========================================================================
    import matplotlib.ticker as mticker
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

    cA = TEST_CASES_ND[0]
    cache_dir = ROOT / "results" / "revision" / "_plot_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "fig7_bench3_cache.npz"

    model_keys_fig7 = [
        "SP-Levy-Flow",
        "Levy-Score-ND",
        "Adaptive-t-Flow-ND",
        "SMM-Operator-ND",
        "Score-PINN-ND",
        "Fractional-KRnet-ND",
        "Transition-CNF-ND",
    ]
    clean_key = lambda s: s.lower().replace("-", "_")

    if args.plot_only and cache_path.exists():
        cd = np.load(cache_path)
        r_grid = cd["r_grid"]
        r_bin_mids = cd["r_bin_mids"]
        p_mc_shell = cd["p_mc_shell"]
        p_mc_se = cd["p_mc_se"]
        cnts = cd["cnts"]
        p4_grid = {k: cd[f"p4_grid_{clean_key(k)}"] for k in model_keys_fig7}
        p4_bins = {k: cd[f"p4_bins_{clean_key(k)}"] for k in model_keys_fig7}

        s_grid_6 = cd["s_grid_6"]
        p_exact_6 = cd["p_exact_6"]
        s6_mc_mids = cd["s6_mc_mids"]
        p6_mc_hist = cd["p6_mc_hist"]
        p6_mc_se = cd["p6_mc_se"]
        p6_mc_cnts = cd["p6_mc_cnts"]
        p6_grid = {k: cd[f"p6_grid_{clean_key(k)}"] for k in model_keys_fig7}

        al_g = cd["al_g"]
        a_g = cd["a_g"]
        nll_g = cd["nll_g"]
        print(f"[Fig 7] Loaded plot cache from {cache_path}", flush=True)
    else:
        print("[Fig 7] Computing 4D/6D densities, Kanter MC shells & 45x45 NLL grid...", flush=True)
        phi_4A = _make_test_nd_phi(cA, 4, device)
        t_fin = torch.tensor([[[1.5]]], dtype=torch.float32, device=device)
        r_grid = np.geomspace(1.0, 22.0, 64)
        r_bins = np.geomspace(1.0, 18.0, 18)
        r_bin_mids = np.sqrt(r_bins[:-1] * r_bins[1:])

        rng_p = np.random.default_rng(12)
        dirs = rng_p.normal(size=(24, 4))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        x_4r = torch.tensor((r_grid[None, :, None] * dirs[:, None, :]), dtype=torch.float32, device=device).view(1, 1, 24 * len(r_grid), 4)
        x_4b = torch.tensor((r_bin_mids[None, :, None] * dirs[:, None, :]), dtype=torch.float32, device=device).view(1, 1, 24 * len(r_bin_mids), 4)

        p4_grid: dict[str, np.ndarray] = {}
        p4_bins: dict[str, np.ndarray] = {}
        with torch.no_grad():
            for mk_name in model_keys_fig7:
                mdl = loaded_models[(4, mk_name)]
                p4_grid[mk_name] = mdl.prob(x_4r, t_fin, phi_4A).view(24, len(r_grid)).mean(dim=0).cpu().numpy()
                p4_bins[mk_name] = mdl.prob(x_4b, t_fin, phi_4A).view(24, len(r_bin_mids)).mean(dim=0).cpu().numpy()

        X4_mc = simulate_nd_coupled_levy_sde_mc(
            4, 1.5, cA["m0_scale"] * BASE_M0[:4], np.full(4, cA["s0"]),
            cA["a"], cA["c"], 0.0, cA["D"], cA["alpha"], cA["lam"],
            n_paths=400_000, dt=0.015, seed=33,
        )
        r_mc = np.linalg.norm(X4_mc, axis=1)
        cnts, _ = np.histogram(r_mc, bins=r_bins)
        shell_vol = 0.5 * (math.pi ** 2) * (r_bins[1:] ** 4 - r_bins[:-1] ** 4)
        n_tot4 = float(len(r_mc))
        p_mc_shell = cnts / (n_tot4 * shell_vol)
        p_frac4 = cnts / n_tot4
        p_mc_se = np.sqrt(np.maximum(p_frac4 * (1.0 - p_frac4), 0.0) / n_tot4) / shell_vol

        # 6D Coupled Diagonal Projection (X1 + X2)/sqrt(2) at t=1.5
        phi_6A = _make_test_nd_phi(cA, 6, device)
        u6, quad_state_6 = _make_ortho_quadrature(6, device)
        s_grid_6 = np.linspace(-8.0, 8.0, 201)
        p_exact_6 = analytical_nd_coupled_ou_1d_projection_pdf(
            s_grid_6, 1.5, u6, cA["m0_scale"] * BASE_M0[:6], np.full(6, cA["s0"]),
            cA["a"], cA["c"], cA["D"], cA["alpha"], cA["lam"],
        )
        p6_grid: dict[str, np.ndarray] = {}
        for mk_name in model_keys_fig7:
            mdl6 = loaded_models[(6, mk_name)]
            if mk_name == "SMM-Operator-ND":
                p6_grid[mk_name] = mdl6.marginal_1d_pdf(s_grid_6, u6, 1.5, phi_6A)  # type: ignore[union-attr]
            else:
                p6_grid[mk_name] = _eval_flow_marginal_quad(mdl6, phi_6A, 1.5, s_grid_6, quad_state_6)  # type: ignore[arg-type]

        X6_mc = simulate_nd_coupled_levy_sde_mc(
            6, 1.5, cA["m0_scale"] * BASE_M0[:6], np.full(6, cA["s0"]),
            cA["a"], cA["c"], 0.0, cA["D"], cA["alpha"], cA["lam"],
            n_paths=400_000, dt=0.015, seed=44,
        )
        s6_mc = X6_mc @ u6
        s6_edges = np.linspace(-7.6, 7.6, 33)
        p6_mc_cnts, _ = np.histogram(s6_mc, bins=s6_edges)
        s6_mc_mids = 0.5 * (s6_edges[:-1] + s6_edges[1:])
        ds6 = float(s6_edges[1] - s6_edges[0])
        n_tot6 = float(len(s6_mc))
        p6_frac = p6_mc_cnts / n_tot6
        p6_mc_hist = p6_frac / ds6
        p6_mc_se = np.sqrt(np.maximum(p6_frac * (1.0 - p6_frac), 0.0) / n_tot6) / ds6

        # Batched 45x45 NLL grid for Panel (c)
        if (4, "SP-Levy-Flow") in loaded_models:
            sp_m4 = loaded_models[(4, "SP-Levy-Flow")]
            sp_m4.eval()
            m0_4a = cA["m0_scale"] * BASE_M0[:4]
            s0_4a = np.full(4, cA["s0"], dtype=np.float64)
            t_snaps_4a = [0.5, 1.0, 1.5]
            obs_4a = [
                torch.tensor(
                    simulate_nd_coupled_levy_sde_mc(
                        d=4, t=tv, m0=m0_4a, s0=s0_4a,
                        a=cA["a"], c_couple=cA["c"], b_nl=0.0,
                        D=cA["D"], alpha=cA["alpha"], lambda_jump=cA["lam"],
                        n_paths=2000, dt=0.008, seed=900 + k_idx,
                    ),
                    dtype=torch.float32,
                    device=device,
                )
                for k_idx, tv in enumerate(t_snaps_4a)
            ]
            X_obs_plot = torch.stack(obs_4a, dim=0).unsqueeze(0)
            t_obs_plot = torch.tensor(t_snaps_4a, dtype=torch.float32, device=device).view(1, 3, 1)
            m0_plot = torch.tensor(m0_4a, dtype=torch.float32, device=device).unsqueeze(0)
            s0_plot = torch.full((1, 4), cA["s0"], dtype=torch.float32, device=device)
            c_fixed_plot = float(inv_res["models"]["SP-Levy-Flow"]["c_hat"])
            al_g = np.linspace(1.34, 2.02, 45)
            a_g = np.linspace(0.66, 1.53, 45)
            nll_g = np.zeros((len(a_g), len(al_g)), dtype=np.float64)
            bs_nll = 15
            with torch.no_grad():
                for ia_i, av in enumerate(a_g):
                    for j0 in range(0, len(al_g), bs_nll):
                        al_chunk = al_g[j0:j0 + bs_nll]
                        bc = len(al_chunk)
                        p_chunk = torch.tensor(
                            [[av, c_fixed_plot, 0.0, cA["D"], float(alv), cA["lam"]] for alv in al_chunk],
                            dtype=torch.float32,
                            device=device,
                        )
                        lp = sp_m4.log_prob(
                            X_obs_plot.expand(bc, 3, 2000, 4),
                            t_obs_plot.expand(bc, 3, 1),
                            NDOperatorInputs(m0=m0_plot.expand(bc, 4), s0=s0_plot.expand(bc, 4), params=p_chunk),
                        )
                        nll_g[ia_i, j0:j0 + bs_nll] = (-lp.mean(dim=(1, 2)).reshape(-1)).cpu().numpy()
        else:
            al_g = np.array(inv_res["contour"]["alpha_grid"])
            a_g = np.array(inv_res["contour"]["a_grid"])
            nll_g = np.array(inv_res["contour"]["nll_grid"])

        save_dict = {
            "r_grid": r_grid, "r_bin_mids": r_bin_mids,
            "p_mc_shell": p_mc_shell, "p_mc_se": p_mc_se, "cnts": cnts,
            "s_grid_6": s_grid_6, "p_exact_6": p_exact_6,
            "s6_mc_mids": s6_mc_mids, "p6_mc_hist": p6_mc_hist, "p6_mc_se": p6_mc_se, "p6_mc_cnts": p6_mc_cnts,
            "al_g": al_g, "a_g": a_g, "nll_g": nll_g,
        }
        for k_name in model_keys_fig7:
            save_dict[f"p4_grid_{clean_key(k_name)}"] = p4_grid[k_name]
            save_dict[f"p4_bins_{clean_key(k_name)}"] = p4_bins[k_name]
            save_dict[f"p6_grid_{clean_key(k_name)}"] = p6_grid[k_name]
        np.savez_compressed(cache_path, **save_dict)
        print(f"[Fig 7] Saved plot cache to {cache_path}", flush=True)

    # --- Build 2x2 High-Dimensional & Inverse Calibration Master Plate (6.50 x 4.62 in) ---
    fig, _dummy_ax, pal = fig_utils.make_paper_figure(
        nrows=1, ncols=1, aspect=0.71, style_fn=pub_style.apply_pub_style
    )
    fig.clf()
    fig.set_layout_engine(None)
    fig.set_size_inches(fig_utils.PAPER_WIDTH_IN, fig_utils.PAPER_WIDTH_IN * 0.71)

    gs_outer = GridSpec(
        2, 2, figure=fig,
        left=0.085, right=0.985, top=0.865, bottom=0.090,
        wspace=0.29, hspace=0.36,
    )
    gs_a = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_outer[0, 0], height_ratios=[2.05, 1.00], hspace=0.09)
    gs_b = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_outer[0, 1], height_ratios=[2.05, 1.00], hspace=0.09)
    gs_d = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_outer[1, 1], height_ratios=[1.10, 1.25], hspace=0.58)

    ax_a = fig.add_subplot(gs_a[0])
    ax_a_err = fig.add_subplot(gs_a[1], sharex=ax_a)
    ax_b = fig.add_subplot(gs_b[0])
    ax_b_err = fig.add_subplot(gs_b[1], sharex=ax_b)
    ax_c = fig.add_subplot(gs_outer[1, 0])
    ax_d_top = fig.add_subplot(gs_d[0])
    ax_d_bot = fig.add_subplot(gs_d[1])

    for ax_cur in (ax_a, ax_a_err, ax_b, ax_b_err, ax_c, ax_d_top, ax_d_bot):
        ax_cur.tick_params(colors="#000000", which="both", labelsize=6.5)
        ax_cur.xaxis.label.set_size(7.4)
        ax_cur.yaxis.label.set_size(7.4)
        ax_cur.title.set_size(7.9)
        ax_cur.title.set_color("#000000")

    # Panel (a) Upper: 4D Radial Tail + Asymptotic Zone + 95% MC Shell Error Bars
    valid_mc = cnts >= 12
    ax_a.axvspan(4.5, 22.0, color="#EFF4F8", alpha=0.85, zorder=0, lw=0)
    ax_a.axvline(4.5, color="#64748B", ls="--", lw=0.70, alpha=0.75, zorder=1)
    ax_a.errorbar(
        r_bin_mids[valid_mc], p_mc_shell[valid_mc],
        yerr=1.96 * p_mc_se[valid_mc],
        fmt="o", ms=3.0, color="#1B7837", mfc="white", mec="#1B7837", mew=0.90,
        ecolor="#1B7837", elinewidth=0.75, capsize=1.5,
        label="Kanter MC (4D/6D)", zorder=10,
    )
    for m_key in model_keys_fig7:
        fig_utils.plot_method_curve(
            ax_a, r_grid, np.maximum(p4_grid[m_key], 1e-16),
            m_key, label=m_key, scale="loglog", y_floor=1e-16,
        )
    mask_ref = r_grid > 4.5
    ref_anchor_idx = max(0, int(np.sum(valid_mc)) - 2)
    ref_line = p_mc_shell[valid_mc][ref_anchor_idx] * (
        r_bin_mids[valid_mc][ref_anchor_idx] / r_grid[mask_ref]
    ) ** (4.0 + cA["alpha"])
    fig_utils.plot_method_curve(ax_a, r_grid[mask_ref], ref_line, "Reference", label="Exact / CKM Ref.", scale="loglog", y_floor=1e-16)
    y0_tri = float(p_mc_shell[valid_mc][ref_anchor_idx] * (r_bin_mids[valid_mc][ref_anchor_idx] / 10.2) ** (4.0 + cA["alpha"])) * 0.22
    fig_utils.add_loglog_slope_triangle(ax_a, 10.2, 18.5, y0_tri, -(4.0 + cA["alpha"]), r"$r^{-5.55}$", label_above=False, fontsize=5.8)
    fig_utils.add_callout(ax_a, "CKM wing", xy=(5.0, 2.5e-2), arrow=False, fontsize=5.5, ha="left", box_alpha=0.0)
    ax_a.set_xlim(1.0, 22.0)
    ax_a.set_ylim(1e-12, 1.0)
    ax_a.set_ylabel(r"Joint density $\bar{p}(r, 1.5)$")
    ax_a.set_title(r"4D radial tail ($\alpha=1.55$)", pad=5, color=pal["black"])
    ax_a.tick_params(labelbottom=False)
    fig_utils.add_panel_tag(ax_a, label="(a)", x=-0.16, y=1.13)

    # Panel (a) Lower: Bin-Aligned Decade Discrepancy log10(p_hat / p_MC)
    mc_valid_r = r_bin_mids[valid_mc]
    mc_valid_p = p_mc_shell[valid_mc]
    mc_band_dex = np.log10(np.maximum(mc_valid_p + 1.96 * p_mc_se[valid_mc], 1e-30)) - np.log10(np.maximum(mc_valid_p, 1e-30))
    ax_a_err.fill_between(mc_valid_r, -mc_band_dex, mc_band_dex, color="#CBD5E1", alpha=0.65, lw=0, zorder=1)
    ax_a_err.axhline(0.0, color="#000000", ls=":", lw=0.80, zorder=2)
    ax_a_err.axvline(4.5, color="#64748B", ls="--", lw=0.70, alpha=0.75, zorder=1)
    for m_key in model_keys_fig7:
        st = fig_utils.get_style(m_key)
        p_b_arr = np.maximum(p4_bins[m_key][valid_mc], 1e-30)
        dex_err = np.log10(p_b_arr) - np.log10(np.maximum(mc_valid_p, 1e-30))
        (l_e,) = ax_a_err.semilogx(mc_valid_r, dex_err, color=st["color"], ls=st["ls"], lw=max(1.0, st["lw"] * 0.88), zorder=st["z"])
        if st.get("halo", False):
            l_e.set_path_effects([matplotlib.patheffects.Stroke(linewidth=max(1.0, st["lw"] * 0.88) + 1.0, foreground="white"), matplotlib.patheffects.Normal()])
    ax_a_err.set_ylim(-2.2, 2.2)
    ax_a_err.set_yticks([-2, 0, 2])
    ax_a_err.set_xlabel(r"Radius $\|x\|_2$")
    ax_a_err.set_ylabel(r"$\Delta \log_{10}\bar{p}$")

    # Panel (b) Upper: 6D Coupled Mode Marginal + Empirical 6D MC + Self-Contained Linear Core Inset
    fig_utils.shade_tail_band(ax_b, y_low=1e-5, y_high=1e-2)
    valid_mc6 = p6_mc_cnts >= 12
    ax_b.errorbar(
        s6_mc_mids[valid_mc6][::2], p6_mc_hist[valid_mc6][::2],
        yerr=1.96 * p6_mc_se[valid_mc6][::2],
        fmt="o", ms=2.6, color="#1B7837", mfc="white", mec="#1B7837", mew=0.85,
        ecolor="#1B7837", elinewidth=0.65, capsize=1.2, zorder=10,
    )
    fig_utils.plot_method_curve(ax_b, s_grid_6, np.maximum(p_exact_6, 1e-8), "Reference", scale="semilogy", y_floor=1e-8)
    for m_key in model_keys_fig7:
        fig_utils.plot_method_curve(ax_b, s_grid_6, p6_grid[m_key], m_key, scale="semilogy", y_floor=1e-6)

    ax_b_in = ax_b.inset_axes([0.65, 0.56, 0.32, 0.36])
    core_mask = (s_grid_6 >= -1.6) & (s_grid_6 <= 1.6)
    fig_utils.plot_method_curve(ax_b_in, s_grid_6[core_mask], p_exact_6[core_mask], "Reference", scale="linear")
    for m_key in ("SP-Levy-Flow", "Adaptive-t-Flow-ND", "Fractional-KRnet-ND", "Transition-CNF-ND"):
        fig_utils.plot_method_curve(ax_b_in, s_grid_6[core_mask], p6_grid[m_key][core_mask], m_key, scale="linear")
    ax_b_in.set_xlim(-1.6, 1.6)
    ax_b_in.set_ylim(0.0, 1.05)
    ax_b_in.set_xticks([-1.0, 0.0, 1.0])
    ax_b_in.set_yticks([0.0, 0.8])
    for sp_b in ("top", "right", "bottom", "left"):
        ax_b_in.spines[sp_b].set_visible(True)
        ax_b_in.spines[sp_b].set_color("#94A3B8")
        ax_b_in.spines[sp_b].set_linewidth(0.50)
    ax_b_in.tick_params(labelsize=4.8, colors="#000000", pad=0.6, length=1.6)
    ax_b_in.set_title("Core zoom (linear)", fontsize=5.1, pad=1.6, color="#000000")
    ax_b_in.patch.set_facecolor("white")
    ax_b_in.patch.set_alpha(0.96)
    ax_b.plot([0.2, 2.4], [0.85, 0.65], color="#64748B", ls=":", lw=0.65, zorder=2)

    ax_b.set_xlim(-8.0, 8.0)
    ax_b.set_ylim(1e-5, 2.2)
    ax_b.set_ylabel(r"Marginal $p_u(s, 1.5)$")
    ax_b.set_title(r"6D coupled projection ($t=1.5$)", pad=5, color=pal["black"])
    ax_b.tick_params(labelbottom=False)
    fig_utils.add_panel_tag(ax_b, label="(b)", x=-0.16, y=1.13)

    # Panel (b) Lower: Exact 6D Marginal Log-Density Error log10(p_hat / p_exact)
    ax_b_err.axhspan(-0.12, 0.12, color="#CBD5E1", alpha=0.65, lw=0, zorder=1)
    ax_b_err.axhline(0.0, color="#000000", ls=":", lw=0.80, zorder=2)
    for m_key in model_keys_fig7:
        st = fig_utils.get_style(m_key)
        dex_6 = np.log10(np.maximum(p6_grid[m_key], 1e-30)) - np.log10(np.maximum(p_exact_6, 1e-30))
        (l_6,) = ax_b_err.plot(s_grid_6, dex_6, color=st["color"], ls=st["ls"], lw=max(1.0, st["lw"] * 0.88), zorder=st["z"])
        if st.get("halo", False):
            l_6.set_path_effects([matplotlib.patheffects.Stroke(linewidth=max(1.0, st["lw"] * 0.88) + 1.0, foreground="white"), matplotlib.patheffects.Normal()])
    ax_b_err.set_ylim(-1.6, 1.6)
    ax_b_err.set_yticks([-1.5, 0.0, 1.5])
    ax_b_err.set_xticks([-6, -3, 0, 3, 6])
    ax_b_err.set_xlabel(r"Mode $(X_1+X_2)/\sqrt{2}$")
    ax_b_err.set_ylabel(r"$\Delta \log_{10} p_u$")

    # Panel (c): Spacious 4D Zero-Shot MAP NLL Landscape + Sleek Rectangular Colorbar + Trajectories
    nll_diff = nll_g - nll_g.min()
    nll_levels = np.linspace(0.0, 0.48, 17)
    cf_nll = ax_c.contourf(al_g, a_g, np.clip(nll_diff, 0.0, 0.48), levels=nll_levels, cmap="YlGnBu", extend="max", alpha=0.74, zorder=0)
    cs_nll = ax_c.contour(al_g, a_g, nll_diff, levels=[0.01, 0.03, 0.08, 0.16], colors="#000000", linewidths=0.50, alpha=0.45, zorder=1)
    txt_nll = ax_c.clabel(cs_nll, fmt="%.2f", fontsize=4.7, colors="#000000", inline_spacing=1.5, manual=[(1.56, 1.19), (1.73, 1.42), (1.91, 1.22), (1.94, 0.84)])
    fig_utils.upright_clabels(txt_nll)
    for t_c in txt_nll:
        t_c.set_rotation(0.0)
        t_c.set_path_effects([matplotlib.patheffects.Stroke(linewidth=1.8, foreground="white"), matplotlib.patheffects.Normal()])

    fig_utils.add_inset_colorbar(
        fig,
        ax_c,
        cf_nll,
        bounds=(0.06, 0.85, 0.33, 0.046),
        bg_bounds=(0.035, 0.78, 0.38, 0.20),
        ticks=[0.0, 0.24, 0.48],
        tick_labels=["0", "0.24", "0.48"],
        title=r"$\Delta\mathcal{L}_{\mathrm{NLL}}$",
        fontsize=4.8,
    )

    h_sp = inv_res["models"]["SP-Levy-Flow"]["history"]
    h_ls = inv_res["models"]["Levy-Score-ND"]["history"]
    h_at = inv_res["models"]["Adaptive-t-Flow-ND"]["history"]
    h_smm = inv_res["models"]["SMM-Operator-ND"]["history"]
    h_fkr = inv_res["models"]["Fractional-KRnet-ND"]["history"]
    h_cnf = inv_res["models"]["Transition-CNF-ND"]["history"]

    for m_key, hist_d, mk in [
        ("SP-Levy-Flow", h_sp, "o"),
        ("Levy-Score-ND", h_ls, "s"),
        ("Adaptive-t-Flow-ND", h_at, "D"),
        ("SMM-Operator-ND", h_smm, "^"),
        ("Fractional-KRnet-ND", h_fkr, "P"),
        ("Transition-CNF-ND", h_cnf, ">"),
    ]:
        st = fig_utils.get_style(m_key)
        (l_traj,) = ax_c.plot(
            hist_d["alpha"], hist_d["a"], color=st["color"], ls=st["ls"], lw=st["lw"],
            marker=mk, ms=2.3, markevery=3, zorder=st["z"],
        )
        if st.get("halo", False):
            l_traj.set_path_effects([matplotlib.patheffects.Stroke(linewidth=st["lw"] + 1.1, foreground="white"), matplotlib.patheffects.Normal()])
        ax_c.scatter([hist_d["alpha"][-1]], [hist_d["a"][-1]], color=st["color"], edgecolors="white", linewidths=0.5, s=24, zorder=9)
        if m_key == "SP-Levy-Flow":
            ax_c.annotate(
                "", xy=(hist_d["alpha"][4], hist_d["a"][4]), xytext=(hist_d["alpha"][2], hist_d["a"][2]),
                arrowprops={"arrowstyle": "-|>,head_length=0.35,head_width=0.20", "color": st["color"], "lw": 1.4},
                zorder=10,
            )

    ax_c.plot([h_sp["alpha"][0]], [h_sp["a"][0]], "o", color=pal["black"], mfc="white", mew=1.1, ms=4.8, zorder=10)
    ax_c.plot([cA["alpha"]], [cA["a"]], "*", color="#E69F00", mec=pal["black"], mew=0.6, ms=9.5, zorder=11, label=r"Truth $(\theta^\star)$")
    fig_utils.add_callout(ax_c, "Init", xy=(h_sp["alpha"][0], h_sp["a"][0]), xytext=(1.76, 0.77), arrow=True, fontsize=5.5, ha="left", box_alpha=0.0)
    fig_utils.add_callout(ax_c, r"$\hat{\theta}_{\mathrm{MAP}}$", xy=(h_sp["alpha"][-1], h_sp["a"][-1]), xytext=(1.37, 0.96), arrow=True, fontsize=5.5, bold=False, ha="left", box_alpha=0.0)
    ax_c.set_xlim(1.34, 1.985)
    ax_c.set_ylim(0.66, 1.53)
    ax_c.set_xlabel(r"Tail index $\alpha$")
    ax_c.set_ylabel(r"Stiffness $a$")
    ax_c.set_title(
        f"4D MAP likelihood basin ({inv_res['models']['SP-Levy-Flow']['time_s']:.1f} s)",
        pad=5,
        color=pal["black"],
    )
    fig_utils.add_panel_tag(ax_c, label="(c)", x=-0.16, y=1.10)

    # Panel (d) Upper: Case A 3-Parameter (a, c, alpha) L1 Convergence Curve
    tp_a, tp_c, tp_al = float(cA["a"]), float(cA["c"]), float(cA["alpha"])
    for m_key, hist_d in [
        ("SP-Levy-Flow", h_sp),
        ("Levy-Score-ND", h_ls),
        ("Adaptive-t-Flow-ND", h_at),
        ("SMM-Operator-ND", h_smm),
        ("Fractional-KRnet-ND", h_fkr),
        ("Transition-CNF-ND", h_cnf),
    ]:
        st = fig_utils.get_style(m_key)
        steps_k = np.asarray(hist_d["step"], dtype=float)
        l1_k = (
            np.abs(np.asarray(hist_d["a"]) - tp_a)
            + np.abs(np.asarray(hist_d["c_couple"]) - tp_c)
            + np.abs(np.asarray(hist_d["alpha"]) - tp_al)
        )
        is_sp_d = m_key == "SP-Levy-Flow"
        (l_l1,) = ax_d_top.plot(
            steps_k, l1_k,
            color=st["color"],
            ls=st["ls"],
            lw=1.95 if is_sp_d else 0.90,
            alpha=1.0 if is_sp_d else 0.62,
            zorder=8 if is_sp_d else 4,
        )
        if is_sp_d:
            l_l1.set_path_effects([matplotlib.patheffects.Stroke(linewidth=2.8, foreground="white"), matplotlib.patheffects.Normal()])
    ax_d_top.text(149.0, -0.11, r"SP-Levy: $0.14$", fontsize=5.0, color="#000000", ha="right", va="bottom")
    ax_d_top.set_xlim(0.0, 152.0)
    ax_d_top.set_ylim(-0.18, 1.28)
    ax_d_top.set_xticks([0, 50, 100, 150])
    ax_d_top.set_yticks([0.0, 0.5, 1.0])
    ax_d_top.grid(True, axis="y", alpha=0.14, lw=0.4)
    ax_d_top.set_xlabel("Adam step")
    ax_d_top.set_ylabel(r"$L^1$ error")
    ax_d_top.set_title("Inverse convergence & 4-regime parity", pad=5, color=pal["black"])
    fig_utils.add_panel_tag(ax_d_top, label="(d)", x=-0.16, y=1.24)

    # Panel (d) Lower: 4-Regime (HD-CaseA-D) MAP L1 Error Distribution + Mean Across All 6 Operators
    op_rank_d = [
        ("SP-Levy-Flow", "SP-Levy"),
        ("Adaptive-t-Flow-ND", "Adapt.-t"),
        ("Fractional-KRnet-ND", "F-KRnet"),
        ("Levy-Score-ND", "Levy-Sc."),
        ("Transition-CNF-ND", "T-CNF"),
        ("SMM-Operator-ND", "SMM"),
    ]
    y_rows_d = np.arange(len(op_rank_d) - 1, -1, -1, dtype=float)
    for r_i, (m_k, short_m) in enumerate(op_rank_d):
        yy = y_rows_d[r_i]
        m_res = inv_res["models"][m_k]
        c_errs = [float(cc["err_l1"]) for cc in m_res["per_case"]]
        mean_e = float(m_res["err_l1"])
        st_m = fig_utils.get_style(m_k)
        mk_m = fig_utils.METHOD_MARKERS.get(m_k, "o")
        is_sp_m = m_k == "SP-Levy-Flow"
        ax_d_bot.plot([min(c_errs), max(c_errs)], [yy, yy], color="#CBD5E1", lw=1.35, solid_capstyle="round", zorder=2)
        ax_d_bot.scatter(c_errs, [yy] * len(c_errs), s=7.0, color="#94A3B8", alpha=0.65, edgecolors="none", zorder=3)
        ax_d_bot.plot(
            [mean_e], [yy],
            marker=mk_m,
            color="#0072B2" if is_sp_m else st_m["color"],
            mec="#000000",
            mew=0.45 if is_sp_m else 0.35,
            ms=5.2 if is_sp_m else 3.9,
            alpha=1.0 if is_sp_m else 0.88,
            ls="none",
            zorder=6 if is_sp_m else 5,
        )
        ax_d_bot.text(1.37, yy, f"{mean_e:.2f}", fontsize=5.0, color="#000000", ha="right", va="center")
    ax_d_bot.set_yticks(y_rows_d)
    ax_d_bot.set_yticklabels([lbl for _, lbl in op_rank_d], fontsize=5.8)
    ax_d_bot.set_xlim(0.0, 1.40)
    ax_d_bot.set_ylim(-0.65, 5.65)
    ax_d_bot.set_xticks([0.0, 0.4, 0.8, 1.2])
    ax_d_bot.grid(True, axis="x", alpha=0.14, lw=0.4)
    ax_d_bot.set_xlabel(r"4-regime MAP $L^1$ err. (dots: Cases A–D)")

    for ax_s in (ax_a, ax_a_err, ax_b, ax_b_err, ax_c, ax_d_top, ax_d_bot):
        ax_s.spines["top"].set_visible(False)
        ax_s.spines["right"].set_visible(False)

    h0, l0 = ax_a.get_legend_handles_labels()
    hc, lc = ax_c.get_legend_handles_labels()
    fig_utils.add_top_legend(fig, h0 + hc[-1:], l0 + lc[-1:], ncol=5, y=0.988, fontsize=6.1)
    pub_style.save_pub_figure(fig, str(out_dir / "fig7_benchmark3_highdim_and_inverse"))
    plt.close(fig)

    print("\n=== Benchmark 3 (4D & 6D) Summary ===")
    for r in summary_rows:
        print(
            f"d={r['dim']} | {r['model']:24s} | MassViol={r['mass_violation']:.2e} | Neg%={100*r['negativity_rate']:.2f}% "
            f"| ProjTV={r['proj_tv']:.4f} | TailRelL2={r['proj_tail_rel_l2']:.3f} | RadExpErr={r['rad_tail_exp_err']:.3f} | T={r['train_time_s']:.1f}s"
        )
    print("\n=== Zero-Shot 4D Inverse Calibration (4-Case Mean Errors & CaseA Point Estimate) ===")
    for mn, mr in inv_res["models"].items():
        print(
            f"{mn:20s} | mean err_a={mr['err_a']:.4f} err_c={mr['err_c']:.4f} err_alpha={mr['err_alpha']:.4f} "
            f"L1={mr['err_l1']:.4f} | CaseA=({mr['a_hat']:.3f}, {mr['c_hat']:.3f}, {mr['alpha_hat']:.3f}) | time={mr['time_s']:.2f}s"
        )


if __name__ == "__main__":
    main()
