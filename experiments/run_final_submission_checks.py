"""Final Submission Diagnostics (Items A & B):
1. Diagnostic A2: 4D Nonlinear Duffing at r_thr in {3.50, 13.00} -- depth (6-layer vs 4-layer)
   and tail-collocation calibration diagnostic with 30-rep statistical audit + 2M MC uncertainty.
2. Diagnostic B: Matched-sensor anti-aliasing pair test (Gaussian-mixture p0^(1) vs Student-t p0^(2)
   with beta0=1.20 < alpha=1.60) without vs with Remark 1 beta0 conditioning + Architecture B exact t=0 check.

Output: results/revision/final_submission_checks.json
"""

from __future__ import annotations

import json
import math
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_benchmark3_highdim_and_inverse import TEST_CASES_ND, _make_test_nd_phi
from experiments.run_rare_event_generation import _tail_conditioned_flow_sample_and_estimate
from experiments.run_revision_multidim import NL_TEST_CASES, _make_nl_phi, _nl_flow_log_pide_loss, _sample_nl_batch
from experiments.run_revision_verifications import analytical_heavy_ic_ou_pdf
from experiments.train_utils import aggregate_metrics, predict_on_grid
from src.coupling_flow import AlphaConditionedCouplingFlow, NDOperatorInputs
from src.losses import compute_gauge_centered_log_pide_residual, compute_ic_loss_gibbs
from src.metrics import compute_all_metrics
from src.models import CompactifiedGibbsDeepONet, OperatorInputs
from src.reference_solvers import analytical_ou_pdf
from src.utils import gauss_legendre_1d, resolve_device, set_seed


def _train_or_load_4d_nl_variant(
    name: str,
    ckpt_path: Path,
    n_layers: int,
    tail_calibrated: bool,
    device: torch.device,
) -> tuple[AlphaConditionedCouplingFlow, float]:
    nl_center = (0.15, 0.40, 0.65, 0.175, 1.66, 0.27)
    nl_scale = (0.35, 0.20, 0.20, 0.06, 0.20, 0.12)
    t_max = 1.5
    mdl = AlphaConditionedCouplingFlow(
        dim=4, num_params=6, n_layers=n_layers, branch_hidden_dims=[64, 64],
        coupling_hidden_dims=[64, 64], latent_dim=48, drift_degree_gamma=3,
        t_max=t_max, param_center=nl_center, param_scale=nl_scale, use_student_t_base=True,
    ).to(device)
    if ckpt_path.exists():
        mdl.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        mdl.eval()
        print(f"  [A2] Loaded {ckpt_path.name}", flush=True)
        return mdl, 0.0

    print(f"  [A2] Training {name} (n_layers={n_layers}, tail_cal={tail_calibrated}, 200 epochs)...", flush=True)
    t0 = time.perf_counter()
    set_seed(42)
    opt_f = torch.optim.AdamW(mdl.parameters(), lr=1.5e-3, weight_decay=1e-5)
    sch_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=200, eta_min=1e-4)
    for ep in range(1, 201):
        mdl.train()
        phi = _sample_nl_batch(8, 4, device)
        t_sl = 0.02 + (t_max - 0.02) * torch.rand(8, 4, 1, device=device)
        with torch.no_grad():
            if not tail_calibrated:
                x_c = mdl.sample(16, t_sl, phi)[0].clamp(-8.0, 8.0)
                u_d = torch.randn(8, 4, 10, 4, device=device)
                u_d = u_d / u_d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                x_p = torch.cat([x_c, (1.5 + 3.5 * torch.rand(8, 4, 10, 1, device=device)) * u_d], dim=2)
            else:
                x_c = mdl.sample(12, t_sl, phi)[0].clamp(-16.0, 16.0)
                u_d1 = torch.randn(8, 4, 7, 4, device=device)
                u_d1 = u_d1 / u_d1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                r_mid = 1.5 + 3.5 * torch.rand(8, 4, 7, 1, device=device)
                u_d2 = torch.randn(8, 4, 7, 4, device=device)
                u_d2 = u_d2 / u_d2.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                r_far = torch.exp(math.log(5.0) + (math.log(16.0) - math.log(5.0)) * torch.rand(8, 4, 7, 1, device=device))
                x_p = torch.cat([x_c, r_mid * u_d1, r_far * u_d2], dim=2)
        opt_f.zero_grad(set_to_none=True)
        loss_f = _nl_flow_log_pide_loss(mdl, x_p, t_sl, phi, eps=0.05, n_local=10, n_bulk=20)
        if math.isfinite(loss_f.item()):
            loss_f.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.5)
            opt_f.step()
        sch_f.step()
        if ep % 50 == 0:
            print(f"    epoch {ep}/200 loss={loss_f.item():.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    elapsed = time.perf_counter() - t0
    torch.save(mdl.state_dict(), ckpt_path)
    mdl.eval()
    return mdl, elapsed


def _eval_30rep_4d_duffing(mdl: AlphaConditionedCouplingFlow, phi: NDOperatorInputs, thrs=(3.50, 13.00), n_reps=30) -> dict:
    rep_p = {f"{r:.2f}": [] for r in thrs}
    rep_ex = {f"{r:.2f}": [] for r in thrs}
    rep_ess_tail = {f"{r:.2f}": [] for r in thrs}
    g_ess, g_cv = [], []
    for rep in range(n_reps):
        res_rep = _tail_conditioned_flow_sample_and_estimate(
            mdl, phi, t_val=1.0, r_thresholds=list(thrs), n_gen=16384, eta_def=0.05, seed=3001 + rep
        )
        w = res_rep["weights"]
        g_cv.append(float(np.std(w, ddof=1) / max(float(np.mean(w)), 1e-30)))
        g_ess.append(float((np.sum(w) ** 2) / max(np.sum(w * w), 1e-30)))
        for r in thrs:
            k = f"{r:.2f}"
            rep_p[k].append(float(res_rep["thresholds"][k]["p_exceed"]))
            rep_ex[k].append(float(res_rep["thresholds"][k]["mean_excess"]))
            rep_ess_tail[k].append(float(res_rep["thresholds"][k]["ess_tail"]))

    summary = {
        "n_params": int(sum(p.numel() for p in mdl.parameters())),
        "global_weight_cv_mean": float(np.mean(g_cv)),
        "global_ess_mean": float(np.mean(g_ess)),
        "thresholds": {},
    }
    for r in thrs:
        k = f"{r:.2f}"
        p_arr = np.asarray(rep_p[k], dtype=np.float64)
        ex_arr = np.asarray(rep_ex[k], dtype=np.float64)
        ex_valid = ex_arr[np.isfinite(ex_arr)]
        ess_arr = np.asarray(rep_ess_tail[k], dtype=np.float64)
        p_mean = float(np.mean(p_arr))
        p_sd = float(np.std(p_arr, ddof=1))
        p_se_mean = p_sd / math.sqrt(n_reps)
        ex_mean = float(np.mean(ex_valid))
        ex_sd = float(np.std(ex_valid, ddof=1))
        ex_se_mean = ex_sd / math.sqrt(len(ex_valid))
        summary["thresholds"][k] = {
            "p_mean": p_mean,
            "p_sd_single_run": p_sd,
            "p_se_mean": p_se_mean,
            "p_ci95_halfwidth": 1.96 * p_se_mean,
            "p_rse_single_run": p_sd / max(p_mean, 1e-30),
            "ex_mean": ex_mean,
            "ex_sd_single_run": ex_sd,
            "ex_se_mean": ex_se_mean,
            "ex_ci95_halfwidth": 1.96 * ex_se_mean,
            "ess_tail_mean": float(np.mean(ess_arr)),
            "ess_tail_min": float(np.min(ess_arr)),
        }
    return summary


def run_diagnostic_a2(device: torch.device) -> dict:
    print("\n=== Diagnostic A2: 4D Nonlinear Duffing Depth & Tail-Collocation Calibration ===", flush=True)
    rev_dir = ROOT / "results" / "revision"
    ref_json = json.loads((rev_dir / "rare_event_generation.json").read_text(encoding="utf-8"))
    cache = np.load(rev_dir / "_plot_cache" / "fig9_rare_event_cache.npz")
    mc4_ex_se = cache["mc4_ref_ex_se"]  # thresholds [2.2, 3.5, 5.5, 8.5, 13.0]
    mc2m = ref_json["app_4d_duffing"]["mc_2m"]["thresholds"]
    mc100k = ref_json["app_4d_duffing"]["mc_100k"]["thresholds"]

    phi4 = _make_nl_phi(NL_TEST_CASES[0], 4, device)
    variants = [
        ("baseline_4layer", rev_dir / "b5_4d_nl_sp_levy_flow.pt", 4, False),
        ("deep_6layer", rev_dir / "b5_4d_nl_sp_levy_flow_6layer.pt", 6, False),
        ("tailcal_4layer", rev_dir / "b5_4d_nl_sp_levy_flow_tailcal.pt", 4, True),
    ]
    res = {
        "mc2m_reference": {
            "3.50": {
                "hits": int(mc2m["3.50"]["count"]),
                "p": float(mc2m["3.50"]["p_exceed"]),
                "p_se": float(mc2m["3.50"]["p_se"]),
                "p_ci95": 1.96 * float(mc2m["3.50"]["p_se"]),
                "p_rse": float(mc2m["3.50"]["rel_se"]),
                "ex": float(mc2m["3.50"]["mean_excess"]),
                "ex_se": float(mc4_ex_se[1]),
                "ex_ci95": 1.96 * float(mc4_ex_se[1]),
            },
            "13.00": {
                "hits": int(mc2m["13.00"]["count"]),
                "p": float(mc2m["13.00"]["p_exceed"]),
                "p_se": float(mc2m["13.00"]["p_se"]),
                "p_ci95": 1.96 * float(mc2m["13.00"]["p_se"]),
                "p_rse": float(mc2m["13.00"]["rel_se"]),
                "ex": float(mc2m["13.00"]["mean_excess"]),
                "ex_se": float(mc4_ex_se[4]),
                "ex_ci95": 1.96 * float(mc4_ex_se[4]),
            },
        },
        "mc100k_reference": {
            "13.00": {
                "hits": int(mc100k["13.00"]["count"]),
                "p": float(mc100k["13.00"]["p_exceed"]),
                "p_rse": float(mc100k["13.00"]["rel_se"]),
                "ex": float(mc100k["13.00"]["mean_excess"]),
            }
        },
        "models": {},
    }
    for vname, ckpt, nl, tcal in variants:
        mdl, tr_s = _train_or_load_4d_nl_variant(vname, ckpt, nl, tcal, device)
        ev = _eval_30rep_4d_duffing(mdl, phi4)
        ev["train_time_s"] = tr_s
        res["models"][vname] = ev
        for k in ("3.50", "13.00"):
            s = ev["thresholds"][k]
            print(
                f"  [{vname:16s} r={k}] P={s['p_mean']:.3e}+/-{s['p_ci95_halfwidth']:.2e} "
                f"(RSE={100*s['p_rse_single_run']:.2f}%, ESS={s['ess_tail_mean']:.1f}) | "
                f"Ex={s['ex_mean']:.3f}+/-{s['ex_ci95_halfwidth']:.3f}",
                flush=True,
            )
    return res


def run_diagnostic_b(device: torch.device) -> dict:
    print("\n=== Diagnostic B: Matched-Sensor Anti-Aliasing Pair & Architecture B Exact t=0 ===", flush=True)
    m1_dir = ROOT / "results" / "milestone1"
    rev_dir = ROOT / "results" / "revision"
    m3_dir = ROOT / "results" / "milestone3"

    beta0 = 1.20
    s0_t = 0.60
    a_t, D_t, alpha_t, lam_t = -1.0, 0.20, 1.60, 0.30
    sensor_np = np.linspace(-5.0, 5.0, 64, dtype=np.float64)
    c0 = math.gamma(0.5 * (beta0 + 1.0)) / (math.gamma(0.5 * beta0) * math.sqrt(math.pi * beta0) * s0_t)
    p0_stud_fn = lambda x: c0 * ((1.0 + (x / s0_t) ** 2 / beta0) ** (-0.5 * (beta0 + 1.0)))
    y_target = p0_stud_fn(sensor_np)

    # Fit 3-component symmetric zero-mean Gaussian mixture p0^(1) to Student-t on 64 sensors [-5, 5]
    # Parameterize w = softmax(u_w), sigma = exp(u_s)
    def _gmm_eval(x: np.ndarray, params_opt: np.ndarray) -> tuple[np.ndarray, tuple[float, ...], tuple[float, ...]]:
        uw = np.array([params_opt[0], params_opt[1], 0.0], dtype=np.float64)
        uw -= np.max(uw)
        w = np.exp(uw)
        w = w / np.sum(w)
        s = np.exp(params_opt[2:5])
        vals = np.zeros_like(x, dtype=np.float64)
        for wk, sk in zip(w, s):
            vals += wk * np.exp(-0.5 * (x / sk) ** 2) / (math.sqrt(2.0 * math.pi) * sk)
        return vals, tuple(float(v) for v in w), tuple(float(v) for v in s)

    fit_res = least_squares(
        lambda p: _gmm_eval(sensor_np, p)[0] - y_target,
        x0=np.array([0.4, 0.2, math.log(0.65), math.log(1.6), math.log(3.6)], dtype=np.float64),
        bounds=([-6.0, -6.0, math.log(0.25), math.log(0.4), math.log(0.8)],
                [6.0, 6.0, math.log(2.0), math.log(6.0), math.log(8.0)]),
        max_nfev=4000,
    )
    y_gmm_sens, gmm_weights, gmm_stds = _gmm_eval(sensor_np, fit_res.x)
    sens_max_diff = float(np.max(np.abs(y_gmm_sens - y_target)))
    sens_rel_l2 = float(np.linalg.norm(y_gmm_sens - y_target) / max(np.linalg.norm(y_target), 1e-12))
    print(f"  Fitted 3-GMM weights={tuple(round(v, 4) for v in gmm_weights)} stds={tuple(round(v, 4) for v in gmm_stds)}", flush=True)
    print(f"  Sensor discrepancy on [-5, 5]: max_abs={sens_max_diff:.4e}, rel_L2={sens_rel_l2:.4e}", flush=True)

    # Load frozen sensor-only Benchmark 0 operator (no beta0 conditioning)
    b0_mdl = CompactifiedGibbsDeepONet(
        num_sensors=64, branch_hidden_dims=[80, 80], trunk_hidden_dims=[80, 80],
        latent_dim=48, fourier_features=16, ell=2.0, drift_degree_gamma=1,
        t_max=1.5, n_quadrature=128, tail_exponent_correction=False,
    ).to(device)
    b0_mdl.load_state_dict(torch.load(m1_dir / "b0_sp_levy_deeponet.pt", map_location=device, weights_only=True))
    b0_mdl.eval()

    phi_gmm = OperatorInputs(
        p0_sensors=torch.tensor(y_gmm_sens[None, :], dtype=torch.float32, device=device),
        params=torch.tensor([[a_t, 0.0, D_t, alpha_t, lam_t]], dtype=torch.float32, device=device),
    )
    phi_stud = OperatorInputs(
        p0_sensors=torch.tensor(y_target[None, :], dtype=torch.float32, device=device),
        params=torch.tensor([[a_t, 0.0, D_t, alpha_t, lam_t]], dtype=torch.float32, device=device),
    )

    x_eval = np.linspace(-12.0, 12.0, 601)
    t_evals = [0.5, 1.0, 1.5]
    p0_gmm_grid = _gmm_eval(x_eval, fit_res.x)[0]
    p0_stud_grid = p0_stud_fn(x_eval)

    # Evaluate sensor-only model at t=0 and t>0
    p_gmm_t0, _ = predict_on_grid(b0_mdl, phi_gmm, x_eval, 0.0, device=device)
    p_stud_t0, _ = predict_on_grid(b0_mdl, phi_stud, x_eval, 0.0, device=device)
    eic_gmm_sensor_only = 0.5 * float(np.trapezoid(np.abs(p_gmm_t0 - p0_gmm_grid), x_eval))
    eic_stud_sensor_only = 0.5 * float(np.trapezoid(np.abs(p_stud_t0 - p0_stud_grid), x_eval))

    rows_gmm_so, rows_stud_so, pair_tvs = [], [], []
    for tv in t_evals:
        ref_gmm = analytical_ou_pdf(x_eval, tv, -a_t, D_t, alpha_t, lam_t, p0_weights=gmm_weights, p0_means=(0.0, 0.0, 0.0), p0_stds=gmm_stds)
        ref_stud = analytical_heavy_ic_ou_pdf(x_eval, tv, -a_t, D_t, alpha_t, lam_t, beta0, s0_t)
        pred_gmm, mw_g = predict_on_grid(b0_mdl, phi_gmm, x_eval, tv, device=device)
        pred_stud, mw_s = predict_on_grid(b0_mdl, phi_stud, x_eval, tv, device=device)
        rows_gmm_so.append(compute_all_metrics(x_eval, pred_gmm, ref_gmm, kappa_true=alpha_t, tail_range=(1e-5, 1e-2), whole_space_mass=mw_g))
        rows_stud_so.append(compute_all_metrics(x_eval, pred_stud, ref_stud, kappa_true=beta0, tail_range=(1e-5, 1e-2), whole_space_mass=mw_s))
        pair_tvs.append(0.5 * float(np.trapezoid(np.abs(pred_gmm - pred_stud), x_eval)))

    agg_gmm_so = aggregate_metrics(rows_gmm_so)
    agg_stud_so = aggregate_metrics(rows_stud_so)

    # Train / run Remark 1 Initial-Aware model conditioned on beta0=1.20 (exact setup of run_revision_verifications.py)
    set_seed(42)
    num_sensors, sensor_hw = 64, 5.0
    sensor_x = torch.linspace(-sensor_hw, sensor_hw, num_sensors, device=device)
    gl_n, gl_w, _, _ = gauss_legendre_1d(96, device=device)
    ic_x = gl_n * 6.0
    ic_w = (gl_w * 6.0).view(1, -1, 1)

    ia_mdl = CompactifiedGibbsDeepONet(
        num_sensors=64, branch_hidden_dims=[64, 64], trunk_hidden_dims=[64, 64],
        latent_dim=48, fourier_features=16, ell=2.0, drift_degree_gamma=1, t_max=1.5, n_quadrature=128,
    ).to(device)
    cls_env_ws = type(ia_mdl)._envelope_params_with_scale

    def _ic_aware_env(self_m, b_vec, t, phi):
        _, beta_conf, pi_ckm, mu, c2_q, c1_l, tail_scale = cls_env_ws(self_m, b_vec, t, phi)
        B = b_vec.b_p0.shape[0]
        t_pos = t.clamp_min(0.0)
        a_c = (-phi.a).view(B, *([1] * (t.ndim - 1))).clamp(0.25, 2.5)
        kappa_eff = torch.minimum(phi.alpha.view(B, *([1] * (t.ndim - 1))), torch.full_like(beta_conf, beta0)).clamp_min(1.05)
        p0_s = phi.p0_sensors
        outer_val = 0.5 * (p0_s[:, 0] + p0_s[:, -1]).view(B, *([1] * (t.ndim - 1)))
        pi_ic_t = (outer_val * ((1.0 + (sensor_hw / tail_scale.clamp_min(0.2)) ** 2) ** (0.5 * (1.0 + beta0)))) * torch.exp(-a_c * beta0 * t_pos)
        pi_tot = pi_ic_t + pi_ckm
        return kappa_eff, beta_conf, pi_tot, mu, c2_q, c1_l, tail_scale

    ia_mdl._envelope_params_with_scale = types.MethodType(_ic_aware_env, ia_mdl)  # type: ignore[method-assign]

    def _sample_heavy_batch(bs: int):
        s0_b = 0.45 + 0.35 * torch.rand(bs, 1, device=device)
        a_b = -1.3 + 0.6 * torch.rand(bs, device=device)
        b_b = torch.zeros(bs, device=device)
        D_b = 0.12 + 0.20 * torch.rand(bs, device=device)
        al_b = 1.45 + 0.45 * torch.rand(bs, device=device)
        la_b = 0.15 + 0.25 * torch.rand(bs, device=device)
        c0_v = math.gamma(0.5 * (beta0 + 1.0)) / (math.gamma(0.5 * beta0) * math.sqrt(math.pi * beta0))
        p0_s = (c0_v / s0_b) * (1.0 + (sensor_x.view(1, -1) / s0_b) ** 2 / beta0).pow(-0.5 * (beta0 + 1.0))
        p0_ic = ((c0_v / s0_b) * (1.0 + (ic_x.view(1, -1) / s0_b) ** 2 / beta0).pow(-0.5 * (beta0 + 1.0))).unsqueeze(-1)
        return OperatorInputs(p0_sensors=p0_s, params=torch.stack([a_b, b_b, D_b, al_b, la_b], dim=-1)), p0_ic, torch.log(p0_ic.clamp_min(1e-25))

    opt_w = torch.optim.AdamW(ia_mdl.parameters(), lr=2.5e-3, weight_decay=1e-5)
    for _ in range(180):
        ia_mdl.train()
        opt_w.zero_grad(set_to_none=True)
        phi_w, p0_w, lp0_w = _sample_heavy_batch(12)
        loss_w = compute_ic_loss_gibbs(ia_mdl, ic_x.view(1, -1, 1).expand(12, -1, 1), lp0_w, p0_w, phi_w, ic_w)
        loss_w.backward()
        torch.nn.utils.clip_grad_norm_(ia_mdl.parameters(), 2.0)
        opt_w.step()

    opt = torch.optim.AdamW(ia_mdl.parameters(), lr=1.5e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=220, eta_min=8e-5)
    for _ in range(220):
        ia_mdl.train()
        opt.zero_grad(set_to_none=True)
        phi, p0_ic, lp0_ic = _sample_heavy_batch(10)
        t_col = 0.02 + 1.48 * torch.rand(10, 4, 1, device=device)
        with torch.no_grad():
            b_col = ia_mdl.encode_branch(phi)
            _, cp_col = ia_mdl.compute_log_z_and_weights(t_col.detach(), phi, b_vec=b_col)
            x_bulk, _, _ = ia_mdl.sample_bulk_proposal(cp_col, 18, mu=0.0)
            signs = torch.where(torch.rand(10, 4, 10, 1, device=device) < 0.5, -1.0, 1.0)
            x_tail = signs * (3.0 + 8.0 * torch.rand(10, 4, 10, 1, device=device))
            x_col = torch.cat([x_bulk.clamp(-12.0, 12.0), x_tail], dim=2)
        x_col = x_col.detach().requires_grad_(True)
        res_log, _ = compute_gauge_centered_log_pide_residual(ia_mdl, x_col, t_col, phi, eps=0.05, n_local=12, n_bulk=24, omega=0.5, antithetic=True, gauge_centering=True)
        sw = torch.rsqrt(1.0 + 0.12 * (x_col.detach() ** 2))
        loss = F.huber_loss(res_log * sw, torch.zeros_like(res_log), delta=4.0) + 20.0 * compute_ic_loss_gibbs(ia_mdl, ic_x.view(1, -1, 1).expand(10, -1, 1), lp0_ic, p0_ic, phi, ic_w)
        if math.isfinite(loss.item()):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ia_mdl.parameters(), 2.0)
            opt.step()
        sched.step()

    ia_mdl.eval()
    p_stud_ia_t0, _ = predict_on_grid(ia_mdl, phi_stud, x_eval, 0.0, device=device)
    eic_stud_ia = 0.5 * float(np.trapezoid(np.abs(p_stud_ia_t0 - p0_stud_grid), x_eval))
    rows_stud_ia = []
    for tv in t_evals:
        ref_stud = analytical_heavy_ic_ou_pdf(x_eval, tv, -a_t, D_t, alpha_t, lam_t, beta0, s0_t)
        pred_ia, mw_ia = predict_on_grid(ia_mdl, phi_stud, x_eval, tv, device=device)
        rows_stud_ia.append(compute_all_metrics(x_eval, pred_ia, ref_stud, kappa_true=beta0, tail_range=(1e-5, 1e-2), whole_space_mass=mw_ia))
    agg_stud_ia = aggregate_metrics(rows_stud_ia)

    # Architecture B exact Gaussian t=0 check across saved 4D/6D checkpoints
    arch_b_ic = {}
    with torch.no_grad():
        for lbl, ckpt, dim_v, gamma_v, tc, extra_init in [
            ("4D_OU", m3_dir / "b3_4d_sp_levy_flow.pt", 4, 1, TEST_CASES_ND[0], {}),
            ("6D_OU", m3_dir / "b3_6d_sp_levy_flow.pt", 6, 1, TEST_CASES_ND[0], {}),
            ("4D_Duffing", rev_dir / "b5_4d_nl_sp_levy_flow.pt", 4, 3, NL_TEST_CASES[0], dict(param_center=(0.15, 0.40, 0.65, 0.175, 1.66, 0.27), param_scale=(0.35, 0.20, 0.20, 0.06, 0.20, 0.12))),
        ]:
            fl = AlphaConditionedCouplingFlow(
                dim=dim_v, num_params=6, n_layers=4, branch_hidden_dims=[64, 64],
                coupling_hidden_dims=[64, 64], latent_dim=48, drift_degree_gamma=gamma_v,
                t_max=1.5, use_student_t_base=True, **extra_init,
            ).to(device)
            fl.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            fl.eval()
            phi_v = _make_nl_phi(tc, dim_v, device) if gamma_v == 3 else _make_test_nd_phi(tc, dim_v, device)
            t0_t = torch.zeros(1, 1, 1, device=device)
            x_probe = phi_v.m0.view(1, 1, 1, dim_v) + phi_v.s0.view(1, 1, 1, dim_v) * torch.randn(1, 1, 2048, dim_v, device=device)
            lp_pred = fl.log_prob(x_probe, t0_t, phi_v).squeeze()
            inv_var = 1.0 / (phi_v.s0.view(1, 1, 1, dim_v) ** 2)
            lp_gauss = (-0.5 * dim_v * math.log(2.0 * math.pi) - phi_v.s0.log().sum() - 0.5 * ((x_probe - phi_v.m0.view(1, 1, 1, dim_v)) ** 2 * inv_var).sum(dim=-1)).squeeze()
            max_abs_log_err = float((lp_pred - lp_gauss).abs().max().item())
            max_abs_rel_pdf_err = float(((lp_pred - lp_gauss).exp() - 1.0).abs().max().item())
            arch_b_ic[lbl] = {"max_abs_log_err": max_abs_log_err, "max_rel_pdf_err": max_abs_rel_pdf_err}
            print(f"  [Arch B t=0 {lbl}] max|log p - log N| = {max_abs_log_err:.3e}, max_rel_pdf = {max_abs_rel_pdf_err:.3e}", flush=True)

    print(f"  [Pair Sensor-Only] p0^(1) GMM: E_IC={eic_gmm_sensor_only:.4f}, TailRelL2={agg_gmm_so['tail_rel_l2']:.4f}, ExpErr={agg_gmm_so['tail_exp_err']:.4f}", flush=True)
    print(f"  [Pair Sensor-Only] p0^(2) St-t: E_IC={eic_stud_sensor_only:.4f}, TailRelL2={agg_stud_so['tail_rel_l2']:.4f}, ExpErr={agg_stud_so['tail_exp_err']:.4f}, PairTV_max={max(pair_tvs):.4e}", flush=True)
    print(f"  [Pair Remark1+b0] p0^(2) St-t: E_IC={eic_stud_ia:.4f}, TailRelL2={agg_stud_ia['tail_rel_l2']:.4f}, ExpErr={agg_stud_ia['tail_exp_err']:.4f}", flush=True)

    return {
        "matched_pair_setup": {
            "beta0": beta0,
            "s0": s0_t,
            "ou_params": {"a": a_t, "D": D_t, "alpha": alpha_t, "lam": lam_t},
            "gmm3_weights": list(gmm_weights),
            "gmm3_stds": list(gmm_stds),
            "sensor_max_abs_diff": sens_max_diff,
            "sensor_rel_l2_diff": sens_rel_l2,
        },
        "sensor_only_on_gmm_p1": {
            "e_ic_tv": eic_gmm_sensor_only,
            **agg_gmm_so,
        },
        "sensor_only_on_student_t_p2": {
            "e_ic_tv": eic_stud_sensor_only,
            **agg_stud_so,
        },
        "sensor_only_pairwise_tv_between_p1_p2": {
            "t_evals": t_evals,
            "tv_per_t": pair_tvs,
            "max_tv": float(max(pair_tvs)),
        },
        "remark1_beta0_conditioned_on_student_t_p2": {
            "e_ic_tv": eic_stud_ia,
            **agg_stud_ia,
        },
        "arch_b_exact_t0_gaussian_check": arch_b_ic,
    }


def main() -> None:
    device = resolve_device()
    out = {
        "diagnostic_a2_4d_duffing_depth_tailcal": run_diagnostic_a2(device),
        "diagnostic_b_matched_sensor_antialiasing": run_diagnostic_b(device),
    }
    out_path = ROOT / "results" / "revision" / "final_submission_checks.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved all final submission checks to {out_path}", flush=True)


if __name__ == "__main__":
    main()
