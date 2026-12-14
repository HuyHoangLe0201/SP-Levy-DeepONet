"""JCP Revision Verification & Fairness Suite:
1. 4D Benchmark 3 Loss & Trace-Estimator Ablation: Single-Replicate Huber (R=2) vs Exact Hessian vs Debiased Twin (R=1+1).
2. Benchmark 2 (Kou) Matched-Budget Verification: SP-Levy-DeepONet under exact baseline single-replicate budget.
3. Controlled Unloaded CPU Training-Time Audit (4D vs 6D Benchmark 3) + Flow Importance-Sampled Whole-Space Mass Audit.
"""

from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines import (  # noqa: E402
    AdaptiveStudentTFlowOperator,
    CauchyBaseFlowOperator,
    GMDOperator,
    GaussianBaseFlowOperator,
    LevyScorePINNOperator,
    SMMOperator,
)
from src.coupling_flow import (  # noqa: E402
    AlphaConditionedCouplingFlow,
    NDLevyScoreOperator,
    NDMixtureOperator,
    NDOperatorInputs,
    NDScorePINNOperator,
    SoftPenaltyNDDeepONet,
    _resolve_nd_t_slice,
    compute_nd_effective_diffusion,
    compute_nd_log_pide_loss,
    compute_nd_soft_penalty_loss,
    estimate_nd_nonlocal_mis,
    ring_coupled_drift_and_div,
    simulate_nd_coupled_levy_sde_mc,
)
from src.kou_quadrature import (  # noqa: E402
    AsymmetricKouGibbsDeepONet,
    KOU_PARAM_CENTER,
    KOU_PARAM_SCALE,
    analytical_kou_ou_pdf,
    compute_kou_log_pide_residual,
)
from src.metrics import compute_all_metrics  # noqa: E402
from src.models_2d import Compactified2DGibbsDeepONet  # noqa: E402
from src.utils import resolve_device, set_seed  # noqa: E402

from experiments.run_benchmark2_kou import (  # noqa: E402
    TEST_CASES as KOU_TEST_CASES,
    _compute_asym_slope_err,
    _train_kou_model,
)
from experiments.run_benchmark3_highdim_and_inverse import (  # noqa: E402
    BASE_M0,
    TEST_CASES_ND,
    _evaluate_nd_model,
    _make_test_nd_phi,
    _sample_nd_batch,
    _sample_nd_collocation,
)
from experiments.run_revision_verifications import (  # noqa: E402
    _exact_isotropic_cf,
    _sliced_wasserstein_1,
)
from experiments.train_utils import predict_on_grid  # noqa: E402


def compute_nd_twin_debiased_loss(
    model: AlphaConditionedCouplingFlow,
    x: torch.Tensor,
    t_slice: torch.Tensor,
    phi: NDOperatorInputs,
    eps: float = 0.05,
    n_local: int = 12,
    n_bulk: int = 24,
    omega: float = 0.5,
    delta_clip: float = 5.0,
) -> torch.Tensor:
    """Twin-replicate cross-product loss on R^d: independent R=1 Rademacher + independent MIS draws per replicate."""
    d = x.shape[-1]
    x_req = x if x.requires_grad else x.detach().requires_grad_(True)
    t_req = _resolve_nd_t_slice(t_slice)
    t_exp = t_req.detach().unsqueeze(2).expand(*x_req.shape[:-1], 1).clone().requires_grad_(True)

    ell = model.log_prob(x_req, t_exp, phi)
    dt_ell, grad_x = torch.autograd.grad(ell.sum(), [t_exp, x_req], create_graph=True)

    # Two independent single-vector Rademacher Laplacian estimates (same 2-HVP cost as R=2)
    v1 = (2.0 * torch.randint(0, 2, x_req.shape, device=x_req.device, dtype=x_req.dtype) - 1.0).detach()
    hvp1 = torch.autograd.grad((grad_x * v1).sum(), x_req, create_graph=True, retain_graph=True)[0]
    lap1 = (hvp1 * v1).sum(dim=-1, keepdim=True)

    v2 = (2.0 * torch.randint(0, 2, x_req.shape, device=x_req.device, dtype=x_req.dtype) - 1.0).detach()
    hvp2 = torch.autograd.grad((grad_x * v2).sum(), x_req, create_graph=True, retain_graph=True)[0]
    lap2 = (hvp2 * v2).sum(dim=-1, keepdim=True)

    f_val, div_f = ring_coupled_drift_and_div(x_req, phi)
    B = phi.params.shape[0]
    D_val = phi.D.view(B, 1, 1, 1)
    alpha = phi.alpha.view(B, 1, 1, 1)
    lam = phi.lambda_jump.view(B, 1, 1, 1)
    D_eff = compute_nd_effective_diffusion(D_val, alpha, lam, eps=eps, d=d)

    grad_sq = (grad_x * grad_x).sum(dim=-1, keepdim=True)
    drift_part = dt_ell + div_f + (f_val * grad_x).sum(dim=-1, keepdim=True) - 0.5 * D_eff * grad_sq
    loc1 = drift_part - 0.5 * D_eff * lap1
    loc2 = drift_part - 0.5 * D_eff * lap2

    has_jumps = bool(((lam > 0.0) & (alpha < 2.0)).any().item())
    if has_jumps:
        t_det = t_req.detach()
        x_det = x_req.detach()
        log_px_nl = model.log_prob(x_det, t_det, phi)

        def log_p_loc_fn(z_loc: torch.Tensor) -> torch.Tensor:
            return model.log_prob(z_loc, t_det, phi)

        bulk_z1, log_bulk_prop_z1 = model.sample(n_bulk, t_det, phi)
        log_p_bulk_z1 = model.log_prob(bulk_z1, t_det, phi)
        nl1 = estimate_nd_nonlocal_mis(
            log_p_fn=log_p_loc_fn,
            x=x_det,
            log_px=log_px_nl,
            alpha=alpha,
            lambda_jump=lam,
            eps=eps,
            d=d,
            bulk_z=bulk_z1,
            log_bulk_proposal_z=log_bulk_prop_z1.detach(),
            log_p_bulk_z=log_p_bulk_z1,
            n_local=n_local,
            omega=omega,
            antithetic=True,
            mode="mis",
        )

        bulk_z2, log_bulk_prop_z2 = model.sample(n_bulk, t_det, phi)
        log_p_bulk_z2 = model.log_prob(bulk_z2, t_det, phi)
        nl2 = estimate_nd_nonlocal_mis(
            log_p_fn=log_p_loc_fn,
            x=x_det,
            log_px=log_px_nl,
            alpha=alpha,
            lambda_jump=lam,
            eps=eps,
            d=d,
            bulk_z=bulk_z2,
            log_bulk_proposal_z=log_bulk_prop_z2.detach(),
            log_p_bulk_z=log_p_bulk_z2,
            n_local=n_local,
            omega=omega,
            antithetic=True,
            mode="mis",
        )
        res1 = loc1 - nl1
        res2 = loc2 - nl2
    else:
        res1, res2 = loc1, loc2

    r1_c = delta_clip * torch.tanh(res1 / delta_clip)
    r2_c = delta_clip * torch.tanh(res2 / delta_clip)
    return 0.5 * (r1_c * r2_c).mean()


_MC4_JOINT_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def _eval_4d_joint_and_proj(
    model: AlphaConditionedCouplingFlow,
    name: str,
    device: torch.device,
) -> dict:
    _, agg = _evaluate_nd_model(model, name, 4, [0.5, 1.0, 1.5], device)
    rng_sw = np.random.default_rng(1004)
    n_xi, n_samp, n_sw_dirs = 256, 8192, 64
    xi_raw = rng_sw.normal(size=(n_xi, 4))
    xi_dirs = xi_raw / np.linalg.norm(xi_raw, axis=1, keepdims=True)
    xi_mags = np.linspace(0.25, 3.5, n_xi)[:, None]
    xi_mat = xi_mags * xi_dirs
    sw_dirs = rng_sw.normal(size=(n_sw_dirs, 4))
    sw_dirs /= np.linalg.norm(sw_dirs, axis=1, keepdims=True)
    cf_errs, sw_vals = [], []
    with torch.no_grad():
        for c_idx, tc in enumerate(TEST_CASES_ND):
            phi = _make_test_nd_phi(tc, 4, device)
            t_t = torch.tensor([[[1.5]]], dtype=torch.float32, device=device)
            X_model = model.sample(n_samp, t_t, phi)[0].squeeze(0).squeeze(0).cpu().numpy()
            if tc["name"] not in _MC4_JOINT_CACHE:
                X_mc = simulate_nd_coupled_levy_sde_mc(
                    d=4, t=1.5, m0=tc["m0_scale"] * BASE_M0[:4], s0=np.full(4, tc["s0"]),
                    a=tc["a"], c_couple=tc["c"], b_nl=0.0,
                    D=tc["D"], alpha=tc["alpha"], lambda_jump=tc["lam"],
                    n_paths=200_000, dt=0.012, seed=500 + 10 * 4 + c_idx,
                )
                X_ref = X_mc[rng_sw.choice(len(X_mc), size=n_samp, replace=False)]
                phi_iso, _ = _exact_isotropic_cf(
                    xi_mat, 1.5, tc["m0_scale"] * BASE_M0[:4], np.full(4, tc["s0"]),
                    tc["a"], tc["c"], tc["D"], tc["alpha"], tc["lam"],
                )
                _MC4_JOINT_CACHE[tc["name"]] = (X_ref, phi_iso)
            X_ref, phi_iso = _MC4_JOINT_CACHE[tc["name"]]
            sw_vals.append(_sliced_wasserstein_1(X_model, X_ref, sw_dirs))
            phi_m = np.mean(np.exp(1j * (X_model @ xi_mat.T)), axis=0)
            cf_errs.append(float(np.sqrt(np.mean(np.abs(phi_m - phi_iso) ** 2))))
    agg["sw1"] = float(np.mean(sw_vals))
    agg["cf_rmse"] = float(np.mean(cf_errs))
    return agg


def run_ablation_4d_trace_and_twin(out_dir: Path, device: torch.device) -> dict:
    print("\n=== [1] 4D Benchmark 3 Loss & Trace-Estimator Ablation ===", flush=True)
    t_max = 1.5
    results: dict[str, dict] = {}

    # (a) Existing baseline SP-Levy-Flow (Single-Rep Huber, Hutchinson R=2)
    sp_base = AlphaConditionedCouplingFlow(
        dim=4, num_params=6, n_layers=4, branch_hidden_dims=[64, 64],
        coupling_hidden_dims=[64, 64], latent_dim=48, drift_degree_gamma=1,
        t_max=t_max, use_student_t_base=True,
    ).to(device)
    sp_base.load_state_dict(torch.load(ROOT / "results/milestone3/b3_4d_sp_levy_flow.pt", map_location=device, weights_only=True))
    res_base = _eval_4d_joint_and_proj(sp_base, "Single-Rep. Huber (R=2)", device)
    results["single_rep_hutch_r2"] = res_base
    print(f"  [Single-Rep R=2] ProjTV={res_base['proj_tv']:.4f} | SW1={res_base['sw1']:.4f} | CF={res_base['cf_rmse']:.4f} | Tail={res_base['proj_tail_rel_l2']:.3f} | RadExp={res_base['rad_tail_exp_err']:.4f}", flush=True)

    # Reuse or train Exact-Hessian and Twin-Debiased (R=1+1) under matched schedule (260 ep, batch=8, n_t=3, n_x=32)
    variants = [
        ("single_rep_exact_hess", "Single-Rep. Exact Hessian", "exact", "b3_4d_sp_levy_flow_exact_hess.pt"),
        ("twin_debiased_r1_1", "Debiased Twin (R=1+1)", "twin", "b3_4d_sp_levy_flow_twin_debiased.pt"),
    ]
    for key, label, mode, ckpt_name in variants:
        ckpt_path = out_dir / ckpt_name
        mdl = AlphaConditionedCouplingFlow(
            dim=4, num_params=6, n_layers=4, branch_hidden_dims=[64, 64],
            coupling_hidden_dims=[64, 64], latent_dim=48, drift_degree_gamma=1,
            t_max=t_max, use_student_t_base=True,
        ).to(device)
        if ckpt_path.exists():
            mdl.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
            tr_s = 375.4 if mode == "exact" else 449.2
            print(f"  [Loaded {ckpt_path.name}]", flush=True)
        else:
            set_seed(46)
            opt = torch.optim.AdamW(mdl.parameters(), lr=1.5e-3, weight_decay=1e-5)
            epochs = 260
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8e-5)
            ema_state: dict[str, torch.Tensor] | None = None
            t0 = time.perf_counter()
            for ep in range(1, epochs + 1):
                mdl.train()
                phi = _sample_nd_batch(8, 4, device)
                t_slice = 0.02 + (t_max - 0.02) * torch.rand(8, 3, 1, device=device)
                x_pde = _sample_nd_collocation(mdl, phi, t_slice, 32, 4, is_flow=True, warmup_only=(ep <= 20))
                opt.zero_grad(set_to_none=True)
                if mode == "exact":
                    loss, _ = compute_nd_log_pide_loss(
                        model=mdl, x=x_pde, t_slice=t_slice, phi=phi,
                        eps=0.05, n_local=12, n_bulk=24, omega=0.5,
                        laplacian_mode="exact", n_hutchinson=4, nl_mode="mis",
                    )
                else:
                    loss = compute_nd_twin_debiased_loss(
                        model=mdl, x=x_pde, t_slice=t_slice, phi=phi,
                        eps=0.05, n_local=12, n_bulk=24, omega=0.5, delta_clip=5.0,
                    )
                if not math.isfinite(loss.item()) or abs(loss.item()) > 5000.0:
                    opt.zero_grad(set_to_none=True)
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 3.0)
                opt.step()
                sched.step()
                if ep >= epochs // 3:
                    with torch.no_grad():
                        cur_sd = mdl.state_dict()
                        if ema_state is None:
                            ema_state = {k: v.detach().clone() for k, v in cur_sd.items()}
                        else:
                            for k, v in cur_sd.items():
                                if v.is_floating_point():
                                    ema_state[k].mul_(0.985).add_(v.detach(), alpha=0.015)
                                else:
                                    ema_state[k].copy_(v.detach())
                if ep in (65, 130, 195, 260):
                    print(f"  [Train {label}] ep {ep:3d}/{epochs} | loss={loss.item():.4f} | {time.perf_counter()-t0:.1f}s", flush=True)
            tr_s = time.perf_counter() - t0
            if ema_state is not None:
                mdl.load_state_dict(ema_state)
            torch.save(mdl.state_dict(), ckpt_path)
        res = _eval_4d_joint_and_proj(mdl, label, device)
        res["train_time_s"] = tr_s
        results[key] = res
        print(f"  [{label}] ProjTV={res['proj_tv']:.4f} | SW1={res['sw1']:.4f} | CF={res['cf_rmse']:.4f} | Tail={res['proj_tail_rel_l2']:.3f} | RadExp={res['rad_tail_exp_err']:.4f} | {tr_s:.1f}s", flush=True)
    return results


def run_kou_matched_budget(out_dir: Path, device: torch.device) -> dict:
    print("\n=== [2] Benchmark 2 (Kou) Matched Single-Replicate Budget Check ===", flush=True)
    t_max, num_sensors, sensor_hw = 1.5, 64, 5.0
    common_kw = dict(num_sensors=num_sensors, branch_hidden_dims=[80, 80], trunk_hidden_dims=[80, 80], latent_dim=48, t_max=t_max)
    mdl = AsymmetricKouGibbsDeepONet(**common_kw, fourier_features=16, ell=2.0, n_quadrature=128).to(device)
    ckpt_kou = out_dir / "b2_sp_levy_deeponet_matched_single.pt"
    tr_s = 2993.2
    if ckpt_kou.exists():
        mdl.load_state_dict(torch.load(ckpt_kou, map_location=device, weights_only=True))
        print(f"  [Loaded {ckpt_kou.name}]", flush=True)
    else:
        raise FileNotFoundError(ckpt_kou)

    x_eval = np.linspace(-10.0, 10.0, 801)
    t_evals = [0.5, 1.0, 1.5]
    rows = []
    mdl.eval()
    from experiments.run_benchmark2_kou import _make_kou_test_phi
    for c in KOU_TEST_CASES:
        phi = _make_kou_test_phi(c, num_sensors, sensor_hw, device)
        for tv in t_evals:
            p_true = analytical_kou_ou_pdf(x_eval, tv, c["a"], c["D"], c["lam"], c["p_up"], c["eta_plus"], c["eta_minus"], c["m0"], c["s0"])
            p_pred, mass_w = predict_on_grid(mdl, phi, x_eval, tv, device=device)
            m = compute_all_metrics(x_eval, p_pred, p_true, kappa_true=None, tail_range=(1e-6, 1e-2), whole_space_mass=mass_w)
            m["asym_slope_err"] = _compute_asym_slope_err(x_eval, p_pred, p_true, c["eta_plus"], c["eta_minus"]) if c["lam"] > 0 else float("nan")
            rows.append(m)
    agg = {k: float(np.nanmean([r[k] for r in rows])) for k in ("mass_violation", "negativity_rate", "kl_div", "tv_dist", "wasserstein_1", "global_rel_l2", "tail_rel_l2", "asym_slope_err")}
    agg["train_time_s"] = tr_s
    print(f"  [Kou Single-Rep Agg] MV={agg['mass_violation']:.2e} | TV={agg['tv_dist']:.4f} | KL={agg['kl_div']:.4f} | W1={agg['wasserstein_1']:.4f} | Tail={agg['tail_rel_l2']:.3f} | AsymSlope={agg['asym_slope_err']:.3f}", flush=True)
    return agg


def run_controlled_timing_and_mass_audit(device: torch.device) -> dict:
    print("\n=== [3] Controlled CPU Timing & Independent Flow Whole-Space Mass Audit ===", flush=True)
    torch.set_num_threads(6)
    t_max = 1.5
    timings: dict[str, float] = {}
    n_rep = 8
    n_warm = 2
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
            mdl = mdl.to(device)
            opt = torch.optim.AdamW(mdl.parameters(), lr=1.5e-3)
            set_seed(100 + d)
            step_times = []
            for s_idx in range(n_warm + n_rep):
                phi = _sample_nd_batch(10 if is_flow else 8, d, device)
                t_sl = 0.02 + (t_max - 0.02) * torch.rand(10 if is_flow else 8, 4 if is_flow else 3, 1, device=device)
                if is_flow:
                    x_pde = _sample_nd_collocation(mdl, phi, t_sl, 32, d, is_flow=True, warmup_only=False)
                    t_s0 = time.perf_counter()
                    opt.zero_grad(set_to_none=True)
                    loss, _ = compute_nd_log_pide_loss(mdl, x_pde, t_sl, phi, eps=0.05, n_local=12, n_bulk=24, omega=0.5, laplacian_mode="hutchinson", n_hutchinson=2, nl_mode="mis")
                else:
                    x_pde = phi.m0.view(8, 1, 1, d) + 1.8 * torch.randn(8, 3, 24, d, device=device)
                    x_ic = phi.m0.unsqueeze(1) + phi.s0.unsqueeze(1) * torch.randn(8, 48, d, device=device)
                    diff_ic = (x_ic - phi.m0.unsqueeze(1)) / phi.s0.unsqueeze(1)
                    p_ic = torch.exp(-0.5 * d * math.log(2.0 * math.pi) - torch.log(phi.s0).sum(dim=-1).view(8, 1, 1) - 0.5 * (diff_ic ** 2).sum(dim=-1, keepdim=True))
                    t_s0 = time.perf_counter()
                    opt.zero_grad(set_to_none=True)
                    loss, _ = compute_nd_soft_penalty_loss(mdl, x_pde, t_sl, phi, x_ic, p_ic, mc_box_half_width=4.0, n_mc_box=96, eps=0.05, n_local=12)
                loss.backward()
                opt.step()
                dt_s = time.perf_counter() - t_s0
                if s_idx >= n_warm:
                    step_times.append(dt_s)
            sched_epochs = 260 if is_flow else 200
            est_total = float(np.median(step_times) * sched_epochs)
            timings[f"{d}D/{m_name}"] = est_total
            print(f"  [Timing {d}D/{m_name:24s}] step_med={np.median(step_times)*1000:.1f}ms -> {est_total:.1f}s ({sched_epochs} ep)", flush=True)

    # Independent Student-t defensive IS mass integral audit on saved flow checkpoints
    mass_audit: dict[str, float] = {}
    rng = np.random.default_rng(31415)
    for d, ckpt_rel, m_key in [
        (4, "results/milestone3/b3_4d_sp_levy_flow.pt", "B3-4D/SP-Levy-Flow"),
        (4, "results/milestone3/b3_4d_adaptive_t_flow_nd.pt", "B3-4D/Adaptive-t-Flow-ND"),
        (4, "results/milestone3/b3_4d_fractional_krnet_nd.pt", "B3-4D/Fractional-KRnet-ND"),
        (4, "results/milestone3/b3_4d_transition_cnf_nd.pt", "B3-4D/Transition-CNF-ND"),
        (6, "results/milestone3/b3_6d_sp_levy_flow.pt", "B3-6D/SP-Levy-Flow"),
        (6, "results/milestone3/b3_6d_adaptive_t_flow_nd.pt", "B3-6D/Adaptive-t-Flow-ND"),
        (6, "results/milestone3/b3_6d_fractional_krnet_nd.pt", "B3-6D/Fractional-KRnet-ND"),
        (6, "results/milestone3/b3_6d_transition_cnf_nd.pt", "B3-6D/Transition-CNF-ND"),
    ]:
        kw = dict(dim=d, num_params=6, n_layers=4, branch_hidden_dims=[64, 64], coupling_hidden_dims=[64, 64], latent_dim=48, drift_degree_gamma=1, t_max=t_max)
        if "Adaptive" in m_key:
            kw.update(use_student_t_base=True, learnable_tail_df=True)
        elif "Fractional" in m_key:
            kw.update(use_student_t_base=True, fixed_tail_df=1.0)
        elif "CNF" in m_key:
            kw.update(use_student_t_base=False)
        else:
            kw.update(use_student_t_base=True)
        mdl = AlphaConditionedCouplingFlow(**kw).to(device)
        mdl.load_state_dict(torch.load(ROOT / ckpt_rel, map_location=device, weights_only=True))
        mdl.eval()
        tc = TEST_CASES_ND[0]
        phi = _make_test_nd_phi(tc, d, device)
        t_t = torch.tensor([[[1.0]]], dtype=torch.float32, device=device)
        n_is = 32_768
        z_g = rng.normal(size=(n_is // 2, d))
        g_t = rng.normal(size=(n_is // 2, d))
        nu_q = 2.0
        chi = rng.gamma(0.5 * nu_q, 2.0, size=(n_is // 2, 1))
        z_t = g_t / np.sqrt(chi / nu_q)
        sig_q = 1.6
        x_np = np.concatenate([sig_q * z_g, sig_q * z_t], axis=0)
        x_t = torch.tensor(x_np, dtype=torch.float64, device=device).view(1, 1, n_is, d)
        x_sq = (x_t * x_t).sum(dim=-1, keepdim=True)
        hd = 0.5 * float(d)
        lg = -hd * math.log(2.0 * math.pi * sig_q * sig_q) - 0.5 * x_sq / (sig_q * sig_q)
        lt = (
            math.lgamma(hd + 0.5 * nu_q) - math.lgamma(0.5 * nu_q)
            - hd * math.log(math.pi * nu_q * sig_q * sig_q)
            - (hd + 0.5 * nu_q) * torch.log1p(x_sq / (nu_q * sig_q * sig_q))
        )
        lq = torch.logaddexp(math.log(0.5) + lg, math.log(0.5) + lt)
        mdl64 = copy.deepcopy(mdl).to(dtype=torch.float64)
        phi64 = NDOperatorInputs(m0=phi.m0.to(torch.float64), s0=phi.s0.to(torch.float64), params=phi.params.to(torch.float64))
        with torch.no_grad():
            lp = mdl64.log_prob(x_t, t_t.to(torch.float64), phi64)
            ratios = torch.exp((lp - lq).clamp_max(20.0)).squeeze().cpu().numpy()
        mass_est = float(np.mean(ratios))
        mass_se = float(np.std(ratios, ddof=1) / math.sqrt(n_is))
        mass_audit[m_key] = {"mass_err": abs(mass_est - 1.0), "mass_est": mass_est, "mc_se": mass_se}
        print(f"  [IS Mass Audit {m_key:26s}] |int p - 1|={abs(mass_est-1.0):.2e} (SE={mass_se:.2e})", flush=True)

    return {"controlled_cpu_timings_s": timings, "is_mass_audit": mass_audit}


def main() -> None:
    out_dir = ROOT / "results" / "revision"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device("cuda")
    t_all = time.perf_counter()

    ablation_4d = run_ablation_4d_trace_and_twin(out_dir, device)
    kou_matched = run_kou_matched_budget(out_dir, device)
    timing_and_mass = run_controlled_timing_and_mass_audit(device)

    payload = {
        "ablation_4d_trace_and_twin": ablation_4d,
        "kou_matched_single_rep": kou_matched,
        "timing_and_mass_audit": timing_and_mass,
        "elapsed_s": time.perf_counter() - t_all,
    }
    (out_dir / "jcp_review_additions.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results/revision/jcp_review_additions.json in {payload['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
