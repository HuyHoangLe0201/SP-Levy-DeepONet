"""Post-hoc JCP verification audits on saved SP-Levy checkpoints:
  1. Heavy-tail-aware UQ (30-rep empirical percentiles + rescaled m-out-of-n bootstrap)
     for 6D coupled OU conditional mean excess (kappa = alpha = 1.55 < 2 => infinite 2nd moment).
  2. Local observed Fisher-information / Hessian H(theta_hat) identifiability audit for 4D MAP
     (Case A eigenvalues, condition number, correlations) + snapshot-budget scaling
     N_snapshot in {500, 1000, 2000} verifying SE(theta_j) ~ N_snapshot^{-1/2}.
  3. Complete independent held-out PIDE residual audit across core / transition / extreme-tail
     zones for 1D OU, 1D Duffing, 1D Kou, and 4D Coupled OU, reporting raw RMSE(R_log),
     Q50(|R_log|), operator-scale normalized Q50(R_norm)/Q95(R_norm), density-weighted
     E_{PIDE,p}, and relative density-weighted E_{rel-PIDE,p}.

Outputs:
  - results/revision/jcp_final_audits.json
  - paper/table_pide_residual_audit.tex
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_benchmark0_ou import make_test_phi as make_ou_phi  # noqa: E402
from experiments.run_benchmark1_duffing import make_test_phi as make_duff_phi  # noqa: E402
from experiments.run_benchmark2_kou import _make_kou_test_phi  # noqa: E402
from experiments.run_benchmark3_highdim_and_inverse import BASE_M0, TEST_CASES_ND, _make_test_nd_phi  # noqa: E402
from experiments.run_rare_event_generation import _tail_conditioned_flow_sample_and_estimate  # noqa: E402
from src.coupling_flow import (  # noqa: E402
    AlphaConditionedCouplingFlow,
    NDOperatorInputs,
    compute_nd_effective_diffusion,
    compute_nd_outer_jump_rate,
    estimate_nd_nonlocal_mis,
    ring_coupled_drift_and_div,
    simulate_nd_coupled_levy_sde_mc,
)
from src.kou_quadrature import AsymmetricKouGibbsDeepONet  # noqa: E402
from src.levy_quadrature import compute_effective_diffusion, compute_outer_jump_rate, levy_stable_c1  # noqa: E402
from src.models import CompactifiedGibbsDeepONet  # noqa: E402


def audit_1_6d_heavy_tail_uq(device: torch.device) -> dict:
    print("\n=== Audit 1: 6D Heavy-Tail-Aware UQ for Conditional Mean Excess ===", flush=True)
    mdl6 = AlphaConditionedCouplingFlow(
        dim=6,
        num_params=6,
        n_layers=4,
        branch_hidden_dims=[64, 64],
        coupling_hidden_dims=[64, 64],
        latent_dim=48,
        drift_degree_gamma=1,
        t_max=1.5,
        use_student_t_base=True,
    ).to(device)
    mdl6.load_state_dict(torch.load(ROOT / "results" / "milestone3" / "b3_6d_sp_levy_flow.pt", map_location=device, weights_only=True))
    mdl6.eval()
    phi6 = _make_test_nd_phi(TEST_CASES_ND[0], 6, device)
    kappa = float(TEST_CASES_ND[0]["alpha"])

    thrs = [8.00, 75.00]
    n_reps = 30
    rep_p = {f"{r:.2f}": [] for r in thrs}
    rep_ex = {f"{r:.2f}": [] for r in thrs}
    rep_ess_tail = {f"{r:.2f}": [] for r in thrs}
    pooled_exc_vals = {f"{r:.2f}": [] for r in thrs}
    pooled_exc_wts = {f"{r:.2f}": [] for r in thrs}

    for rep in range(n_reps):
        res_rep = _tail_conditioned_flow_sample_and_estimate(
            mdl6, phi6, t_val=1.0, r_thresholds=thrs, n_gen=16384, eta_def=0.05, seed=3001 + rep
        )
        radii = np.linalg.norm(res_rep["x_gen"], axis=1)
        weights = res_rep["weights"]
        for r in thrs:
            k = f"{r:.2f}"
            rep_p[k].append(float(res_rep["thresholds"][k]["p_exceed"]))
            rep_ex[k].append(float(res_rep["thresholds"][k]["mean_excess"]))
            rep_ess_tail[k].append(float(res_rep["thresholds"][k]["ess_tail"]))
            mask = radii >= r
            pooled_exc_vals[k].append(radii[mask] - r)
            pooled_exc_wts[k].append(weights[mask])

    rng = np.random.default_rng(20270)
    out = {"kappa": kappa, "n_replications": n_reps, "n_gen_per_rep": 16384, "thresholds": {}}
    rate_exp = 1.0 - 1.0 / kappa

    for r in thrs:
        k = f"{r:.2f}"
        p_arr = np.asarray(rep_p[k], dtype=np.float64)
        ex_arr = np.asarray(rep_ex[k], dtype=np.float64)
        ess_arr = np.asarray(rep_ess_tail[k], dtype=np.float64)

        v0 = pooled_exc_vals[k][0]
        w0 = pooled_exc_wts[k][0]
        n0 = len(v0)
        ex0 = float(np.sum(w0 * v0) / np.sum(w0))
        m0 = max(16, int(round(n0 ** (2.0 / 3.0))))
        b_diffs_0 = np.empty(2000, dtype=np.float64)
        for b in range(2000):
            idx = rng.integers(0, n0, size=m0)
            wb = w0[idx]
            vb = v0[idx]
            ex_b = float(np.sum(wb * vb) / np.sum(wb))
            b_diffs_0[b] = (ex_b - ex0) * ((m0 / n0) ** rate_exp)
        lo_m_single = float(ex0 - np.quantile(b_diffs_0, 0.975))
        hi_m_single = float(ex0 - np.quantile(b_diffs_0, 0.025))

        v_pool = np.concatenate(pooled_exc_vals[k])
        w_pool = np.concatenate(pooled_exc_wts[k])
        ex_pool = float(np.sum(w_pool * v_pool) / np.sum(w_pool))

        stats_k = {
            "p_mean": float(np.mean(p_arr)),
            "p_ci95_halfwidth": float(1.96 * np.std(p_arr, ddof=1) / math.sqrt(n_reps)),
            "p_rse_single_run": float(np.std(p_arr, ddof=1) / np.mean(p_arr)),
            "ess_tail_mean": float(np.mean(ess_arr)),
            "ex_mean_30rep": float(np.mean(ex_arr)),
            "ex_median_30rep": float(np.median(ex_arr)),
            "ex_iqr_30rep": [float(np.quantile(ex_arr, 0.25)), float(np.quantile(ex_arr, 0.75))],
            "ex_emp_5_95_30rep": [float(np.quantile(ex_arr, 0.05)), float(np.quantile(ex_arr, 0.95))],
            "ex_emp_2p5_97p5_30rep": [float(np.quantile(ex_arr, 0.025)), float(np.quantile(ex_arr, 0.975))],
            "ex_min_max_30rep": [float(np.min(ex_arr)), float(np.max(ex_arr))],
            "ex_pooled": ex_pool,
            "single_run_n_exceed": int(n0),
            "single_run_m_subsample": int(m0),
            "single_run_ex": ex0,
            "m_out_of_n_95_ci_single_run": [lo_m_single, hi_m_single],
        }
        out["thresholds"][k] = stats_k
        print(
            f"  [6D r={k}] P={stats_k['p_mean']:.3e} +/- {stats_k['p_ci95_halfwidth']:.2e} | "
            f"Ex: mean={stats_k['ex_mean_30rep']:.2f}, median={stats_k['ex_median_30rep']:.2f}, "
            f"5-95%=[{stats_k['ex_emp_5_95_30rep'][0]:.2f}, {stats_k['ex_emp_5_95_30rep'][1]:.2f}]",
            flush=True,
        )
    return out


def audit_2_4d_fisher_hessian(device: torch.device) -> dict:
    print("\n=== Audit 2: 4D MAP Local Observed Fisher Hessian & Snapshot-Budget Scaling ===", flush=True)
    d = 4
    mdl4 = AlphaConditionedCouplingFlow(
        dim=d,
        num_params=6,
        n_layers=4,
        branch_hidden_dims=[64, 64],
        coupling_hidden_dims=[64, 64],
        latent_dim=48,
        drift_degree_gamma=1,
        t_max=1.5,
        use_student_t_base=True,
    ).to(device)
    mdl4.load_state_dict(torch.load(ROOT / "results" / "milestone3" / "b3_4d_sp_levy_flow.pt", map_location=device, weights_only=True))
    mdl4.eval()
    mdl64 = copy.deepcopy(mdl4).to(dtype=torch.float64)

    inv_json = json.loads((ROOT / "results" / "milestone3" / "inverse_calibration_results.json").read_text(encoding="utf-8"))
    sp_res = inv_json["models"]["SP-Levy-Flow"]
    theta_hat = np.array([float(sp_res["a_hat"]), float(sp_res["c_hat"]), float(sp_res["alpha_hat"])], dtype=np.float64)

    tc = TEST_CASES_ND[0]
    t_snaps = [0.5, 1.0, 1.5]
    n_obs = 2000
    m0_np = tc["m0_scale"] * BASE_M0[:d]
    s0_np = np.full(d, tc["s0"], dtype=np.float64)
    obs_list = []
    for k_idx, tv in enumerate(t_snaps):
        X_k = simulate_nd_coupled_levy_sde_mc(
            d=d, t=tv, m0=m0_np, s0=s0_np,
            a=tc["a"], c_couple=tc["c"], b_nl=0.0,
            D=tc["D"], alpha=tc["alpha"], lambda_jump=tc["lam"],
            n_paths=n_obs, dt=0.008, seed=900 + k_idx,
        )
        obs_list.append(torch.tensor(X_k, dtype=torch.float64, device=device))

    X_obs = torch.stack(obs_list, dim=0).unsqueeze(0)  # (1, 3, 2000, 4)
    t_obs = torch.tensor(t_snaps, dtype=torch.float64, device=device).view(1, 3, 1)
    m0_t = torch.tensor(m0_np, dtype=torch.float64, device=device).unsqueeze(0)
    s0_t = torch.full((1, d), tc["s0"], dtype=torch.float64, device=device)
    D_c = torch.tensor(tc["D"], dtype=torch.float64, device=device)
    b0_c = torch.tensor(0.0, dtype=torch.float64, device=device)
    lam_c = torch.tensor(tc["lam"], dtype=torch.float64, device=device)

    def _compute_hessian_for_n(n_snap: int) -> dict:
        X_sub = X_obs[:, :, :n_snap, :]

        def total_nll_fn(th: torch.Tensor) -> torch.Tensor:
            params = torch.stack([th[0], th[1], b0_c, D_c, th[2], lam_c]).unsqueeze(0)
            phi_cur = NDOperatorInputs(m0=m0_t, s0=s0_t, params=params)
            return -mdl64.log_prob(X_sub, t_obs, phi_cur).sum()

        th_t = torch.tensor(theta_hat, dtype=torch.float64, device=device, requires_grad=True)
        nll_val = float(total_nll_fn(th_t).item())
        grad_hat = torch.autograd.grad(total_nll_fn(th_t), th_t)[0].detach().cpu().numpy()
        H_auto = torch.autograd.functional.hessian(total_nll_fn, th_t).detach().cpu().numpy()
        H_sym = 0.5 * (H_auto + H_auto.T)
        evals = np.sort(np.linalg.eigvalsh(H_sym))[::-1]
        cond_num = float(evals[0] / evals[-1])
        cov = np.linalg.inv(H_sym)
        se = np.sqrt(np.diag(cov))
        corr = cov / np.outer(se, se)

        rel_diff_fd = None
        if n_snap == 2000:
            h_fd = 1e-4
            H_fd = np.zeros((3, 3), dtype=np.float64)
            for j in range(3):
                ej = np.zeros(3, dtype=np.float64)
                ej[j] = h_fd
                tp = torch.tensor(theta_hat + ej, dtype=torch.float64, device=device, requires_grad=True)
                tm = torch.tensor(theta_hat - ej, dtype=torch.float64, device=device, requires_grad=True)
                gp = torch.autograd.grad(total_nll_fn(tp), tp)[0].detach().cpu().numpy()
                gm = torch.autograd.grad(total_nll_fn(tm), tm)[0].detach().cpu().numpy()
                H_fd[:, j] = (gp - gm) / (2.0 * h_fd)
            H_fd = 0.5 * (H_fd + H_fd.T)
            rel_diff_fd = float(np.linalg.norm(H_sym - H_fd) / max(np.linalg.norm(H_sym), 1e-12))

        return {
            "n_snapshot_per_slice": int(n_snap),
            "n_total_obs": int(3 * n_snap),
            "total_nll_at_hat": nll_val,
            "grad_at_hat": grad_hat.tolist(),
            "hessian_autograd": H_sym.tolist(),
            "hessian_fd_rel_diff": rel_diff_fd,
            "eigenvalues_desc": evals.tolist(),
            "condition_number": cond_num,
            "asymptotic_se": se.tolist(),
            "correlation_matrix": corr.tolist(),
        }

    snap_results = {}
    for ns in (500, 1000, 2000):
        res_ns = _compute_hessian_for_n(ns)
        snap_results[str(ns)] = res_ns
        se = res_ns["asymptotic_se"]
        ev = res_ns["eigenvalues_desc"]
        print(
            f"  [N_snap={ns}] eig=[{ev[0]:.1f}, {ev[1]:.1f}, {ev[2]:.1f}], cond={res_ns['condition_number']:.2f} | "
            f"SE=({se[0]:.4f}, {se[1]:.4f}, {se[2]:.4f})",
            flush=True,
        )

    n_arr = np.array([500.0, 1000.0, 2000.0])
    se_mat = np.array([snap_results[str(n)]["asymptotic_se"] for n in (500, 1000, 2000)])
    slopes = [float(np.polyfit(np.log(n_arr), np.log(se_mat[:, j]), 1)[0]) for j in range(3)]
    print(f"  Snapshot-budget SE log-log slopes (target -0.50): a={slopes[0]:.3f}, c={slopes[1]:.3f}, alpha={slopes[2]:.3f}", flush=True)

    full_2k = snap_results["2000"]
    return {
        "case": "HD-CaseA",
        "theta_true": [tc["a"], tc["c"], tc["alpha"]],
        "theta_hat": theta_hat.tolist(),
        **full_2k,
        "snapshot_budget_scaling": {
            "budgets": [500, 1000, 2000],
            "by_budget": snap_results,
            "se_loglog_slopes": {"a": slopes[0], "c": slopes[1], "alpha": slopes[2]},
        },
    }


def _eval_1d_levy_residual_points(
    mdl: CompactifiedGibbsDeepONet,
    phi,
    b_vec: torch.Tensor,
    log_z_val: float,
    d_log_z_dt: float,
    case: dict,
    gamma: int,
    x_pts: np.ndarray,
    device: torch.device,
    eps: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t_val = 1.0
    alpha_f = float(case["alpha"])
    lam_f = float(case["lam"])
    D_eff = float(
        compute_effective_diffusion(
            torch.tensor(case["D"], dtype=torch.float64),
            torch.tensor(alpha_f, dtype=torch.float64),
            torch.tensor(lam_f, dtype=torch.float64),
            eps=eps,
        ).item()
    )
    c1 = float(levy_stable_c1(torch.tensor(alpha_f, dtype=torch.float64)).item())
    lam_eps = float(
        compute_outer_jump_rate(
            torch.tensor(alpha_f, dtype=torch.float64),
            torch.tensor(lam_f, dtype=torch.float64),
            eps=eps,
        ).item()
    )
    gl_n, gl_w = np.polynomial.legendre.leggauss(64)
    t_const = torch.tensor([[[t_val]]], dtype=torch.float32, device=device)

    x_t = torch.tensor(x_pts, dtype=torch.float32, device=device).view(1, 1, -1, 1).requires_grad_(True)
    t_exp = torch.full_like(x_t, t_val, requires_grad=True)
    s_raw = mdl.raw_log_density(x_t, t_exp, phi, b_vec=b_vec)
    ds_dt = torch.autograd.grad(s_raw.sum(), t_exp, create_graph=True)[0]
    ds_dx = torch.autograd.grad(s_raw.sum(), x_t, create_graph=True)[0]
    d2s_dx2 = torch.autograd.grad(ds_dx.sum(), x_t, create_graph=False)[0]

    dt_ell = ds_dt.detach().squeeze().cpu().numpy() - d_log_z_dt
    dx_arr = ds_dx.detach().squeeze().cpu().numpy()
    d2x_arr = d2s_dx2.detach().squeeze().cpu().numpy()
    log_px_arr = (s_raw.detach().squeeze().cpu().numpy()) - log_z_val

    res_arr = np.empty(len(x_pts), dtype=np.float64)
    rnorm_arr = np.empty(len(x_pts), dtype=np.float64)
    scale_arr = np.empty(len(x_pts), dtype=np.float64)
    for idx, xv in enumerate(x_pts):
        if gamma == 1:
            drift = case["a"] * xv
            d_drift = case["a"]
        else:
            drift = case["a"] * xv - case["b"] * (xv ** 3)
            d_drift = case["a"] - 3.0 * case["b"] * (xv ** 2)
        t_drift_grad = drift * dx_arr[idx]
        t_diff_lap = 0.5 * D_eff * d2x_arr[idx]
        t_diff_grad2 = 0.5 * D_eff * (dx_arr[idx] ** 2)
        local_res = dt_ell[idx] + d_drift + t_drift_grad - (t_diff_lap + t_diff_grad2)

        cuts = sorted([-1200.0, -40.0, -3.0, 3.0, xv - eps, xv + eps, 40.0, 1200.0])
        z_all, w_all = [], []
        for a_z, b_z in zip(cuts[:-1], cuts[1:]):
            if abs(0.5 * (a_z + b_z) - xv) < eps:
                continue
            z_all.append(0.5 * (a_z + b_z) + 0.5 * (b_z - a_z) * gl_n)
            w_all.append(0.5 * (b_z - a_z) * gl_w)
        z_cat = np.concatenate(z_all)
        w_cat = np.concatenate(w_all)
        with torch.no_grad():
            z_ten = torch.tensor(z_cat, dtype=torch.float32, device=device).view(1, 1, -1, 1)
            log_pz = mdl.raw_log_density(z_ten, t_const.expand_as(z_ten), phi, b_vec=b_vec).squeeze().cpu().numpy() - log_z_val
        ratio = np.exp(np.clip(log_pz - log_px_arr[idx], -80.0, 60.0))
        nu = lam_f * c1 * (np.abs(z_cat - xv) ** (-1.0 - alpha_f))
        g_det = float(np.sum(ratio * nu * w_cat)) - lam_eps

        res_val = local_res - g_det
        denom = 1e-6 + abs(dt_ell[idx]) + abs(d_drift) + abs(t_drift_grad) + abs(t_diff_lap) + abs(t_diff_grad2) + abs(g_det)
        res_arr[idx] = res_val
        scale_arr[idx] = denom
        rnorm_arr[idx] = abs(res_val) / denom

    return res_arr, rnorm_arr, np.exp(log_px_arr), scale_arr


def _eval_1d_levy_system(ckpt_path: Path, t_max: float, gamma: int, case: dict, zones: list[tuple[str, np.ndarray]], device: torch.device) -> dict:
    mdl = CompactifiedGibbsDeepONet(
        num_sensors=64, branch_hidden_dims=[80, 80], trunk_hidden_dims=[80, 80],
        latent_dim=48, fourier_features=16, activation="silu", ell=2.0,
        drift_degree_gamma=gamma, t_max=t_max, n_quadrature=128, tail_exponent_correction=False,
    ).to(device)
    mdl.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    mdl.eval()

    phi = make_ou_phi(case, 64, 5.0, device) if gamma == 1 else make_duff_phi(case, 64, 5.0, device)
    t_slice = torch.tensor([[[1.0]]], dtype=torch.float32, device=device, requires_grad=True)
    b_vec = mdl.encode_branch(phi)
    log_z, _ = mdl.compute_log_z_and_weights(t_slice, phi, b_vec=b_vec)
    d_log_z_dt = float(torch.autograd.grad(log_z.sum(), t_slice, create_graph=False)[0].item())
    log_z_val = float(log_z.item())

    out = {"zones": {}}
    for z_name, x_pts in zones:
        r_arr, rn_arr, _, _ = _eval_1d_levy_residual_points(mdl, phi, b_vec, log_z_val, d_log_z_dt, case, gamma, x_pts, device)
        abs_r = np.abs(r_arr)
        out["zones"][z_name] = {
            "n_pts": int(len(x_pts)),
            "rmse": float(np.sqrt(np.mean(r_arr ** 2))),
            "q50": float(np.quantile(abs_r, 0.50)),
            "q95": float(np.quantile(abs_r, 0.95)),
            "q50_norm": float(np.quantile(rn_arr, 0.50)),
            "q95_norm": float(np.quantile(rn_arr, 0.95)),
            "mean_norm": float(np.mean(rn_arr)),
        }

    # Density-weighted E_{PIDE,p} over [-12, 12] via 192-node composite Gauss-Legendre rule (3 x 64)
    gl_n, gl_w = np.polynomial.legendre.leggauss(64)
    cuts_p = [-12.0, -3.0, 3.0, 12.0]
    x_all, w_all = [], []
    for a_x, b_x in zip(cuts_p[:-1], cuts_p[1:]):
        x_all.append(0.5 * (a_x + b_x) + 0.5 * (b_x - a_x) * gl_n)
        w_all.append(0.5 * (b_x - a_x) * gl_w)
    x_p = np.concatenate(x_all)
    w_p = np.concatenate(w_all)
    r_p, _, p_hat, scale_p = _eval_1d_levy_residual_points(mdl, phi, b_vec, log_z_val, d_log_z_dt, case, gamma, x_p, device)
    e_pide_p = float(np.sqrt(np.sum(w_p * p_hat * (r_p ** 2))))
    e_scale_p = float(np.sqrt(np.sum(w_p * p_hat * (scale_p ** 2))))
    out["e_pide_p"] = e_pide_p
    out["e_rel_pide_p"] = float(e_pide_p / max(e_scale_p, 1e-12))
    out["mass_in_eval_window"] = float(np.sum(w_p * p_hat))
    return out


def _eval_1d_kou_residual_points(
    mdl: AsymmetricKouGibbsDeepONet,
    phi,
    b_vec: torch.Tensor,
    log_z_val: float,
    d_log_z_dt: float,
    case: dict,
    x_pts: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t_val = 1.0
    a_f = float(case["a"])
    D_f = float(case["D"])
    lam_f = float(case["lam"])
    p_up = float(case["p_up"])
    ep = float(case["eta_plus"])
    em = float(case["eta_minus"])

    gl_n, gl_w = np.polynomial.legendre.leggauss(64)
    # Deterministic jump-density integration over y in [-30, 30] split at y = 0
    y_cuts = [-30.0, -8.0, -2.0, 0.0, 2.0, 8.0, 30.0]
    y_all, wy_all = [], []
    for ay, by in zip(y_cuts[:-1], y_cuts[1:]):
        y_all.append(0.5 * (ay + by) + 0.5 * (by - ay) * gl_n)
        wy_all.append(0.5 * (by - ay) * gl_w)
    y_cat = np.concatenate(y_all)
    wy_cat = np.concatenate(wy_all)
    nu_y = np.where(y_cat >= 0.0, p_up * ep * np.exp(-ep * np.maximum(y_cat, 0.0)), (1.0 - p_up) * em * np.exp(em * np.minimum(y_cat, 0.0)))

    t_const = torch.tensor([[[t_val]]], dtype=torch.float32, device=device)
    x_t = torch.tensor(x_pts, dtype=torch.float32, device=device).view(1, 1, -1, 1).requires_grad_(True)
    t_exp = torch.full_like(x_t, t_val, requires_grad=True)
    s_raw = mdl.raw_log_density(x_t, t_exp, phi, b_vec=b_vec)
    ds_dt = torch.autograd.grad(s_raw.sum(), t_exp, create_graph=True)[0]
    ds_dx = torch.autograd.grad(s_raw.sum(), x_t, create_graph=True)[0]
    d2s_dx2 = torch.autograd.grad(ds_dx.sum(), x_t, create_graph=False)[0]

    dt_ell = ds_dt.detach().squeeze().cpu().numpy() - d_log_z_dt
    dx_arr = ds_dx.detach().squeeze().cpu().numpy()
    d2x_arr = d2s_dx2.detach().squeeze().cpu().numpy()
    log_px_arr = (s_raw.detach().squeeze().cpu().numpy()) - log_z_val

    res_arr = np.empty(len(x_pts), dtype=np.float64)
    rnorm_arr = np.empty(len(x_pts), dtype=np.float64)
    scale_arr = np.empty(len(x_pts), dtype=np.float64)
    for idx, xv in enumerate(x_pts):
        t_drift_grad = (a_f * xv) * dx_arr[idx]
        t_diff_lap = 0.5 * D_f * d2x_arr[idx]
        t_diff_grad2 = 0.5 * D_f * (dx_arr[idx] ** 2)
        local_res = dt_ell[idx] + a_f + t_drift_grad - (t_diff_lap + t_diff_grad2)

        # Kou generator I[p](x)/p(x) = lam * int (p(x - y)/p(x) - 1) nu_tilde(y) dy
        z_cat = xv - y_cat
        with torch.no_grad():
            z_ten = torch.tensor(z_cat, dtype=torch.float32, device=device).view(1, 1, -1, 1)
            log_pz = mdl.raw_log_density(z_ten, t_const.expand_as(z_ten), phi, b_vec=b_vec).squeeze().cpu().numpy() - log_z_val
        ratio = np.exp(np.clip(log_pz - log_px_arr[idx], -80.0, 60.0))
        g_det = lam_f * (float(np.sum(ratio * nu_y * wy_cat)) - 1.0)

        res_val = local_res - g_det
        denom = 1e-6 + abs(dt_ell[idx]) + abs(a_f) + abs(t_drift_grad) + abs(t_diff_lap) + abs(t_diff_grad2) + abs(g_det)
        res_arr[idx] = res_val
        scale_arr[idx] = denom
        rnorm_arr[idx] = abs(res_val) / denom

    return res_arr, rnorm_arr, np.exp(log_px_arr), scale_arr


def _eval_1d_kou_system(device: torch.device) -> dict:
    mdl = AsymmetricKouGibbsDeepONet(
        num_sensors=64, branch_hidden_dims=[80, 80], trunk_hidden_dims=[80, 80],
        latent_dim=48, fourier_features=16, ell=2.0, t_max=1.5, n_quadrature=128,
    ).to(device)
    mdl.load_state_dict(torch.load(ROOT / "results" / "milestone2" / "b2_sp_levy_deeponet.pt", map_location=device, weights_only=True))
    mdl.eval()

    # Strictly held-out in-range asymmetric Kou tuple distinct from KouA--KouE
    kou_case = {"a": -0.95, "D": 0.14, "lam": 0.75, "p_up": 0.68, "eta_plus": 2.3, "eta_minus": 3.9, "m0": 0.10, "s0": 0.55}
    phi = _make_kou_test_phi(kou_case, 64, 5.0, device)
    t_slice = torch.tensor([[[1.0]]], dtype=torch.float32, device=device, requires_grad=True)
    b_vec = mdl.encode_branch(phi)
    log_z, _ = mdl.compute_log_z_and_weights(t_slice, phi, b_vec=b_vec)
    d_log_z_dt = float(torch.autograd.grad(log_z.sum(), t_slice, create_graph=False)[0].item())
    log_z_val = float(log_z.item())

    zones = [
        ("Core", np.linspace(-1.5, 1.5, 50)),
        ("Transition", np.concatenate([np.linspace(-3.5, -1.6, 25), np.linspace(1.6, 3.5, 25)])),
        ("Extreme Tail", np.concatenate([np.linspace(-8.0, -3.6, 25), np.linspace(3.6, 8.0, 25)])),
    ]
    out = {"zones": {}}
    for z_name, x_pts in zones:
        r_arr, rn_arr, _, _ = _eval_1d_kou_residual_points(mdl, phi, b_vec, log_z_val, d_log_z_dt, kou_case, x_pts, device)
        abs_r = np.abs(r_arr)
        out["zones"][z_name] = {
            "n_pts": int(len(x_pts)),
            "rmse": float(np.sqrt(np.mean(r_arr ** 2))),
            "q50": float(np.quantile(abs_r, 0.50)),
            "q95": float(np.quantile(abs_r, 0.95)),
            "q50_norm": float(np.quantile(rn_arr, 0.50)),
            "q95_norm": float(np.quantile(rn_arr, 0.95)),
            "mean_norm": float(np.mean(rn_arr)),
        }

    gl_n, gl_w = np.polynomial.legendre.leggauss(64)
    cuts_p = [-10.0, -2.5, 2.5, 10.0]
    x_all, w_all = [], []
    for a_x, b_x in zip(cuts_p[:-1], cuts_p[1:]):
        x_all.append(0.5 * (a_x + b_x) + 0.5 * (b_x - a_x) * gl_n)
        w_all.append(0.5 * (b_x - a_x) * gl_w)
    x_p = np.concatenate(x_all)
    w_p = np.concatenate(w_all)
    r_p, _, p_hat, scale_p = _eval_1d_kou_residual_points(mdl, phi, b_vec, log_z_val, d_log_z_dt, kou_case, x_p, device)
    e_pide_p = float(np.sqrt(np.sum(w_p * p_hat * (r_p ** 2))))
    e_scale_p = float(np.sqrt(np.sum(w_p * p_hat * (scale_p ** 2))))
    out["e_pide_p"] = e_pide_p
    out["e_rel_pide_p"] = float(e_pide_p / max(e_scale_p, 1e-12))
    out["mass_in_eval_window"] = float(np.sum(w_p * p_hat))
    return out


def _eval_4d_residual_points(
    mdl4: AlphaConditionedCouplingFlow,
    phi4: NDOperatorInputs,
    x_ten: torch.Tensor,
    t_slice: torch.Tensor,
    eps: float = 0.05,
    n_local: int = 128,
    n_bulk: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = 4
    x_req = x_ten.detach().requires_grad_(True)
    t_exp = t_slice.detach().unsqueeze(2).expand(*x_req.shape[:-1], 1).clone().requires_grad_(True)
    ell = mdl4.log_prob(x_req, t_exp, phi4)
    dt_ell, grad_x = torch.autograd.grad(ell.sum(), [t_exp, x_req], create_graph=True)

    lap_ell = torch.zeros_like(ell)
    for i in range(d):
        g_i = torch.autograd.grad(grad_x[..., i].sum(), x_req, create_graph=False, retain_graph=True)[0]
        lap_ell = lap_ell + g_i[..., i : i + 1]

    f_val, div_f = ring_coupled_drift_and_div(x_req, phi4)
    D_val = phi4.D.view(1, 1, 1, 1)
    alpha = phi4.alpha.view(1, 1, 1, 1)
    lam = phi4.lambda_jump.view(1, 1, 1, 1)
    D_eff = compute_nd_effective_diffusion(D_val, alpha, lam, eps=eps, d=d)

    t_drift_grad = (f_val * grad_x).sum(dim=-1, keepdim=True)
    t_diff_lap = 0.5 * D_eff * lap_ell
    t_diff_grad2 = 0.5 * D_eff * (grad_x * grad_x).sum(dim=-1, keepdim=True)
    local_res = dt_ell + div_f + t_drift_grad - (t_diff_lap + t_diff_grad2)

    with torch.no_grad():
        t_det = t_slice.detach()
        x_det = x_req.detach()
        log_px_nl = mdl4.log_prob(x_det, t_det, phi4)
        bulk_z, log_bulk_prop_z = mdl4.sample(n_bulk, t_det, phi4)
        log_p_bulk_z = mdl4.log_prob(bulk_z, t_det, phi4)
        nl_term = estimate_nd_nonlocal_mis(
            log_p_fn=lambda z_loc: mdl4.log_prob(z_loc, t_det, phi4),
            x=x_det,
            log_px=log_px_nl,
            alpha=alpha,
            lambda_jump=lam,
            eps=eps,
            d=d,
            bulk_z=bulk_z,
            log_bulk_proposal_z=log_bulk_prop_z.detach(),
            log_p_bulk_z=log_p_bulk_z,
            n_local=n_local,
            omega=0.5,
            antithetic=True,
            mode="mis",
        )
        res_t = local_res.detach() - nl_term
        denom_t = (
            1e-6
            + dt_ell.detach().abs()
            + div_f.detach().abs()
            + t_drift_grad.detach().abs()
            + t_diff_lap.detach().abs()
            + t_diff_grad2.detach().abs()
            + nl_term.abs()
        )
        rnorm_t = res_t.abs() / denom_t
    return res_t.squeeze().cpu().numpy(), rnorm_t.squeeze().cpu().numpy(), denom_t.squeeze().cpu().numpy()


def _eval_4d_ou_system(device: torch.device) -> dict:
    mdl4 = AlphaConditionedCouplingFlow(
        dim=4, num_params=6, n_layers=4, branch_hidden_dims=[64, 64], coupling_hidden_dims=[64, 64],
        latent_dim=48, drift_degree_gamma=1, t_max=1.5, use_student_t_base=True,
    ).to(device)
    mdl4.load_state_dict(torch.load(ROOT / "results" / "milestone3" / "b3_4d_sp_levy_flow.pt", map_location=device, weights_only=True))
    mdl4.eval()

    case_ho = {"a": 1.05, "c": 0.48, "D": 0.20, "alpha": 1.60, "lam": 0.28, "m0_scale": 0.6, "s0": 0.58}
    phi4 = _make_test_nd_phi(case_ho, 4, device)
    t_slice = torch.tensor([[[1.0]]], dtype=torch.float32, device=device)

    rng = np.random.default_rng(9999)
    torch.manual_seed(9999)
    zones_rad = [
        ("Core", 0.2, 2.5, 48),
        ("Transition", 2.5, 6.0, 48),
        ("Extreme Tail", 6.0, 14.0, 48),
    ]
    out = {"zones": {}}
    for z_name, r_lo, r_hi, n_pts in zones_rad:
        dirs = rng.normal(size=(n_pts, 4))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        rad = np.linspace(r_lo, r_hi, n_pts)[:, None]
        x_ten = torch.tensor(rad * dirs, dtype=torch.float32, device=device).view(1, 1, n_pts, 4)
        res_arr, rn_arr, _ = _eval_4d_residual_points(mdl4, phi4, x_ten, t_slice)
        abs_r = np.abs(res_arr)
        out["zones"][z_name] = {
            "n_pts": int(n_pts),
            "rmse": float(np.sqrt(np.mean(res_arr ** 2))),
            "q50": float(np.quantile(abs_r, 0.50)),
            "q95": float(np.quantile(abs_r, 0.95)),
            "q50_norm": float(np.quantile(rn_arr, 0.50)),
            "q95_norm": float(np.quantile(rn_arr, 0.95)),
            "mean_norm": float(np.mean(rn_arr)),
        }

    # Density-weighted E_{PIDE,p} via 256 independent flow draws X ~ p_hat(., t=1.0)
    with torch.no_grad():
        x_flow_draws, _ = mdl4.sample(256, t_slice, phi4)
    r_draws, _, scale_draws = _eval_4d_residual_points(mdl4, phi4, x_flow_draws, t_slice)
    e_pide_p = float(np.sqrt(np.mean(r_draws ** 2)))
    e_scale_p = float(np.sqrt(np.mean(scale_draws ** 2)))
    out["e_pide_p"] = e_pide_p
    out["e_rel_pide_p"] = float(e_pide_p / max(e_scale_p, 1e-12))
    return out


def audit_3_pide_residual(device: torch.device) -> dict:
    print("\n=== Audit 3: Complete Independent Held-Out PIDE Residual Audit (4 Systems) ===", flush=True)
    ou_case = {"a": -1.1, "D": 0.22, "alpha": 1.55, "lam": 0.28, "m0": 0.15, "s0": 0.62}
    ou_zones = [
        ("Core", np.linspace(-1.5, 1.5, 50)),
        ("Transition", np.concatenate([np.linspace(-4.5, -1.6, 25), np.linspace(1.6, 4.5, 25)])),
        ("Extreme Tail", np.concatenate([np.linspace(-12.0, -4.6, 25), np.linspace(4.6, 12.0, 25)])),
    ]
    res_ou = _eval_1d_levy_system(ROOT / "results" / "milestone1" / "b0_sp_levy_deeponet.pt", 1.5, 1, ou_case, ou_zones, device)

    duff_case = {"a": 0.8, "b": 0.7, "D": 0.18, "alpha": 1.50, "lam": 0.25, "m0": -0.25, "s0": 0.58}
    duff_zones = [
        ("Core", np.linspace(-1.5, 1.5, 50)),
        ("Transition", np.concatenate([np.linspace(-3.5, -1.6, 25), np.linspace(1.6, 3.5, 25)])),
        ("Extreme Tail", np.concatenate([np.linspace(-10.0, -3.6, 25), np.linspace(3.6, 10.0, 25)])),
    ]
    res_duff = _eval_1d_levy_system(ROOT / "results" / "milestone1" / "b1_sp_levy_deeponet.pt", 2.0, 3, duff_case, duff_zones, device)

    res_kou = _eval_1d_kou_system(device)
    res_4d = _eval_4d_ou_system(device)

    all_res = {"1D_OU": res_ou, "1D_Duffing": res_duff, "1D_Kou": res_kou, "4D_OU": res_4d}
    for b_key, s_dict in all_res.items():
        print(f"  [{b_key}] E_{{PIDE,p}} = {s_dict['e_pide_p']:.4f}, E_{{rel-PIDE,p}} = {s_dict['e_rel_pide_p']:.4f}", flush=True)
        for z_name, st in s_dict["zones"].items():
            print(
                f"    {z_name:12s}: RMSE={st['rmse']:.4f}, Q50={st['q50']:.4f}, "
                f"Q50_norm={st['q50_norm']:.4f}, Q95_norm={st['q95_norm']:.4f}",
                flush=True,
            )

    lines = [
        r"\begin{table}[width=\linewidth,pos=!htbp]",
        r"\centering",
        r"\caption{Independent held-out PIDE residual audit (zone residuals alongside system-wide density-weighted $E_{\mathrm{PIDE},p}$ and $E_{\mathrm{rel\text{-}PIDE},p}$) at $t = 1.0$.}",
        r"\label{tab:pide_residual_audit}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"\relax System & Zone & Radius Range & $\mathrm{RMSE}(\mathcal{R}_{\log})$ & $Q_{50}(|\mathcal{R}_{\log}|)$ & $Q_{50}(\mathcal{R}_{\mathrm{norm}})$ & $Q_{95}(\mathcal{R}_{\mathrm{norm}})$ & $E_{\mathrm{PIDE},p}$ & $E_{\mathrm{rel\text{-}PIDE},p}$ \\",
        r"\midrule",
    ]
    sys_blocks = [
        ("1D OU", [
            ("Core", r"$|x| \le 1.5$", res_ou["zones"]["Core"]),
            ("Transition", r"$1.5 < |x| \le 4.5$", res_ou["zones"]["Transition"]),
            ("Extreme tail", r"$4.5 < |x| \le 12.0$", res_ou["zones"]["Extreme Tail"]),
        ], res_ou["e_pide_p"], res_ou["e_rel_pide_p"]),
        ("1D Duffing", [
            ("Core", r"$|x| \le 1.5$", res_duff["zones"]["Core"]),
            ("Transition", r"$1.5 < |x| \le 3.5$", res_duff["zones"]["Transition"]),
            ("Extreme tail", r"$3.5 < |x| \le 10.0$", res_duff["zones"]["Extreme Tail"]),
        ], res_duff["e_pide_p"], res_duff["e_rel_pide_p"]),
        ("1D Kou", [
            ("Core", r"$|x| \le 1.5$", res_kou["zones"]["Core"]),
            ("Transition", r"$1.5 < |x| \le 3.5$", res_kou["zones"]["Transition"]),
            ("Extreme tail", r"$3.5 < |x| \le 8.0$", res_kou["zones"]["Extreme Tail"]),
        ], res_kou["e_pide_p"], res_kou["e_rel_pide_p"]),
        ("4D Coupled OU", [
            ("Core", r"$\|x\|_2 \le 2.5$", res_4d["zones"]["Core"]),
            ("Transition", r"$2.5 < \|x\|_2 \le 6.0$", res_4d["zones"]["Transition"]),
            ("Extreme tail", r"$6.0 < \|x\|_2 \le 14.0$", res_4d["zones"]["Extreme Tail"]),
        ], res_4d["e_pide_p"], res_4d["e_rel_pide_p"]),
    ]
    for b_idx, (sys_n, z_rows, e_val, erel_val) in enumerate(sys_blocks):
        if b_idx > 0:
            lines.append(r"\midrule")
        for z_idx, (zn, rng_s, st) in enumerate(z_rows):
            s_col = f"\\multirow{{3}}{{*}}{{{sys_n}}}" if z_idx == 0 else ""
            e_col = f"\\multirow{{3}}{{*}}{{{e_val:.3f}}}" if z_idx == 0 else ""
            erel_col = f"\\multirow{{3}}{{*}}{{{erel_val:.3f}}}" if z_idx == 0 else ""
            lines.append(
                f"\\relax {s_col} & {zn} & {rng_s} & {st['rmse']:.3f} & {st['q50']:.3f} & {st['q50_norm']:.3f} & {st['q95_norm']:.3f} & {e_col} & {erel_col} \\\\"
            )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{adjustbox}",
        r"\end{table}",
        "",
    ]
    (ROOT / "paper" / "table_pide_residual_audit.tex").write_text("\n".join(lines), encoding="utf-8")
    return all_res


def main() -> None:
    device = torch.device("cpu")
    a1 = audit_1_6d_heavy_tail_uq(device)
    a2 = audit_2_4d_fisher_hessian(device)
    a3 = audit_3_pide_residual(device)
    out = {
        "audit1_6d_heavy_tail_uq": a1,
        "audit2_4d_fisher_hessian": a2,
        "audit3_pide_residual": a3,
    }
    out_path = ROOT / "results" / "revision" / "jcp_final_audits.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} and paper/table_pide_residual_audit.tex", flush=True)


if __name__ == "__main__":
    main()
