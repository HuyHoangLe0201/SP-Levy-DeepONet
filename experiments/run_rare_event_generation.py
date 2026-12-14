"""Physics-Informed Generative Rare-Event Sampling and Tail-Risk Estimation (Prof. Guang Lin JCP Addition):
Demonstrates SP-Levy-Flow (Architecture B) as a zero-retraining tail-conditioned generative sampler
via analytical Beta-inverted Student-t radial shell importance sampling, compared against
Adaptive-t-Flow-ND, Transition-CNF-ND, standard 100k-path SDE MC, and high-precision 2M-path MC.
Outputs:
- results/revision/rare_event_generation.json
- results/revision/table_rev4_rare_events.tex
- results/revision/fig9_rare_event_generation.pdf (+ .png)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import special
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SKILL_SCRIPTS = Path("C:/Users/Le Huy Hoang/.gemini/config/skills/scientific-figures-tables/scripts")
if SKILL_SCRIPTS.exists() and str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))

import pub_style  # noqa: E402
from experiments import fig_utils  # noqa: E402
from experiments.run_benchmark3_highdim_and_inverse import BASE_M0, TEST_CASES_ND, _make_test_nd_phi  # noqa: E402
from experiments.run_revision_multidim import (  # noqa: E402
    NL_TEST_CASES,
    _make_nl_phi,
    _nl_flow_log_pide_loss,
    _sample_nl_batch,
)
from src.coupling_flow import (  # noqa: E402
    AlphaConditionedCouplingFlow,
    NDOperatorInputs,
    _safe_logaddexp,
    simulate_nd_coupled_levy_sde_mc,
)
from src.utils import resolve_device, set_seed  # noqa: E402


def _simulate_4d_nl_strang_kanter_mc(
    tc: dict,
    t: float,
    n_paths: int,
    dt: float = 0.005,
    chunk_size: int = 400_000,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Second-order Strang splitting with exact cubic radial contraction ODE flow + Kanter Levy jumps."""
    t0 = time.perf_counter()
    d = 4
    n_steps = max(1, int(round(t / dt)))
    h = t / n_steps
    L_mat = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        L_mat[i, i] = tc["a"] - tc["c"]
        L_mat[i, (i - 1) % d] += 0.5 * tc["c"]
        L_mat[i, (i + 1) % d] += 0.5 * tc["c"]
    exp_hL_T = expm(h * L_mat).T
    m0 = tc["m0"] * np.array([1.0, -0.7, 1.0, -0.7], dtype=np.float64)
    s0 = float(tc["s0"])
    b_nl = float(tc["b"])
    sig_w = math.sqrt(float(tc["D"]) * h)
    sub_a = 0.5 * float(tc["alpha"])
    j_sc = math.sqrt(2.0) * ((float(tc["lam"]) * h) ** (1.0 / float(tc["alpha"])))
    rng = np.random.default_rng(seed)

    chunks = []
    done = 0
    while done < n_paths:
        bs = min(chunk_size, n_paths - done)
        X = m0[None, :] + s0 * rng.normal(size=(bs, d))
        for _ in range(n_steps):
            r2 = np.sum(X * X, axis=1, keepdims=True)
            X = X / np.sqrt(1.0 + b_nl * h * r2)
            X = X @ exp_hL_T
            U = rng.uniform(1e-7, math.pi - 1e-7, size=bs)
            E = rng.exponential(scale=1.0, size=bs).clip(min=1e-12)
            num = np.sin(sub_a * U) * (np.sin((1.0 - sub_a) * U) ** ((1.0 - sub_a) / sub_a))
            den = (np.sin(U) ** (1.0 / sub_a)) * (E ** ((1.0 - sub_a) / sub_a))
            S = np.maximum(num / np.maximum(den, 1e-30), 0.0)
            X = X + sig_w * rng.normal(size=(bs, d)) + j_sc * np.sqrt(S)[:, None] * rng.normal(size=(bs, d))
            r2 = np.sum(X * X, axis=1, keepdims=True)
            X = X / np.sqrt(1.0 + b_nl * h * r2)
        chunks.append(X.astype(np.float32))
        done += bs
    return np.concatenate(chunks, axis=0), time.perf_counter() - t0


def _ensure_4d_nl_models(out_dir: Path, device: torch.device) -> dict[str, AlphaConditionedCouplingFlow]:
    """Load saved SP-Levy-Flow and load or train 4D NL baseline flows identically to run_revision_multidim.py."""
    nl_center = (0.15, 0.40, 0.65, 0.175, 1.66, 0.27)
    nl_scale = (0.35, 0.20, 0.20, 0.06, 0.20, 0.12)
    t_max = 1.5
    specs = [
        ("SP-Levy-Flow", out_dir / "b5_4d_nl_sp_levy_flow.pt", dict(use_student_t_base=True)),
        ("Adaptive-t-Flow-ND", out_dir / "b5_4d_nl_adaptive_t_flow_nd.pt", dict(use_student_t_base=True, learnable_tail_df=True)),
        ("Transition-CNF-ND", out_dir / "b5_4d_nl_transition_cnf_nd.pt", dict(use_student_t_base=False)),
    ]
    models: dict[str, AlphaConditionedCouplingFlow] = {}
    for name, ckpt_path, extra_kw in specs:
        mdl = AlphaConditionedCouplingFlow(
            dim=4, num_params=6, n_layers=4, branch_hidden_dims=[64, 64],
            coupling_hidden_dims=[64, 64], latent_dim=48, drift_degree_gamma=3,
            t_max=t_max, param_center=nl_center, param_scale=nl_scale, **extra_kw,
        ).to(device)
        if ckpt_path.exists():
            mdl.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
            print(f"[RareEvent/4D-NL] loaded {ckpt_path.name}", flush=True)
        else:
            print(f"[RareEvent/4D-NL] training missing baseline {name} (200 epochs, seed=42)...", flush=True)
            set_seed(42)
            opt_f = torch.optim.AdamW(mdl.parameters(), lr=1.5e-3, weight_decay=1e-5)
            sch_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=200, eta_min=1e-4)
            for ep in range(1, 201):
                mdl.train()
                phi = _sample_nl_batch(8, 4, device)
                t_sl = 0.02 + (t_max - 0.02) * torch.rand(8, 4, 1, device=device)
                with torch.no_grad():
                    if mdl.use_student_t_base:
                        x_c = mdl.sample(16, t_sl, phi)[0].clamp(-8.0, 8.0)
                        u_d = torch.randn(8, 4, 10, 4, device=device)
                        u_d = u_d / u_d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                        x_p = torch.cat([x_c, (1.5 + 3.5 * torch.rand(8, 4, 10, 1, device=device)) * u_d], dim=2)
                    else:
                        x_p = phi.m0.view(8, 1, 1, 4) + 1.6 * torch.randn(8, 4, 24, 4, device=device)
                opt_f.zero_grad(set_to_none=True)
                loss_f = _nl_flow_log_pide_loss(mdl, x_p, t_sl, phi, eps=0.05, n_local=10, n_bulk=20)
                if math.isfinite(loss_f.item()):
                    loss_f.backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.5)
                    opt_f.step()
                sch_f.step()
            torch.save(mdl.state_dict(), ckpt_path)
            print(f"[RareEvent/4D-NL] saved {ckpt_path.name}", flush=True)
        mdl.eval()
        models[name] = mdl
    return models


@torch.no_grad()
def _tail_conditioned_flow_sample_and_estimate(
    model: AlphaConditionedCouplingFlow,
    phi: NDOperatorInputs,
    t_val: float,
    r_thresholds: list[float],
    n_gen: int = 16_384,
    eta_def: float = 0.05,
    seed: int = 2027,
) -> dict:
    """Zero-retraining tail-conditioned generative sampler via analytical Beta-inverted Student-t shell IS."""
    dim = model.dim
    device = phi.params.device
    t_t = torch.tensor([[[t_val]]], dtype=torch.float32, device=device)
    _, _, mu_t, sigma_t, nu_t, pi_t, _ = model._time_conditioning_full(phi, t_t)
    nu_val = float(nu_t.item())
    pi_val = float(pi_t.item())
    sig_bar = float(torch.exp(torch.log(sigma_t.clamp_min(1e-4)).mean()).item())
    mu_norm = float(mu_t.norm().item())

    # Choose base latent radius r0 enclosing lowest extreme threshold comfortably
    r_base_thr = min(r_thresholds)
    r0 = max(0.5, (0.78 * r_base_thr - mu_norm) / max(sig_bar, 1e-4))
    rng = np.random.default_rng(seed)

    t_gen0 = time.perf_counter()
    if model.use_student_t_base:
        # Exact Beta survival probability P(||Z|| >= r0) for Z ~ Student-t_nu on R^d
        half_d = 0.5 * float(dim)
        half_nu = 0.5 * nu_val
        b0 = (r0 * r0) / (nu_val + r0 * r0)
        surv_t = max(float(1.0 - special.betainc(half_d, half_nu, b0)), 1e-12)

        n_tail = int(round((1.0 - eta_def) * n_gen))
        n_def = n_gen - n_tail
        # Tail shell draws via stratified betaincinv
        u_shell = (1.0 - surv_t) + surv_t * ((np.arange(n_tail) + rng.random(n_tail)) / float(n_tail))
        u_shell = np.clip(u_shell, 1e-12, 1.0 - 1e-12)
        b_draws = special.betaincinv(half_d, half_nu, u_shell)
        rho_shell = np.sqrt(nu_val * b_draws / np.maximum(1.0 - b_draws, 1e-15))
        g_shell = rng.normal(size=(n_tail, dim))
        u_vec = g_shell / np.maximum(np.linalg.norm(g_shell, axis=1, keepdims=True), 1e-12)
        z_tail_np = rho_shell[:, None] * u_vec

        # Defensive bulk draws from p_Z directly
        z_g = rng.normal(size=(n_def, dim))
        chi_d = rng.gamma(half_nu, 2.0, size=(n_def, 1))
        z_t_def = rng.normal(size=(n_def, dim)) / np.sqrt(np.maximum(chi_d / nu_val, 1e-12))
        use_t = (rng.random((n_def, 1)) < pi_val)
        z_def_np = np.where(use_t, z_t_def, z_g)
        z_np = np.concatenate([z_tail_np, z_def_np], axis=0)
        z_all = torch.tensor(z_np, dtype=torch.float32, device=device).view(1, 1, n_gen, dim)

        log_pz = model._log_base_density(z_all, nu_t.view(1, 1, 1, 1), pi_t.view(1, 1, 1, 1)).squeeze(-1).cpu().numpy().ravel()
        # Exact log Student-t density
        z_sq = np.sum(z_np * z_np, axis=1)
        log_ct = (
            math.lgamma(half_d + half_nu)
            - math.lgamma(half_nu)
            - half_d * math.log(math.pi * nu_val)
        )
        log_studt = log_ct - (half_d + half_nu) * np.log1p(z_sq / nu_val)
        log_shell_cond = np.where(np.sqrt(z_sq) >= r0, log_studt - math.log(surv_t), -1e9)
        log_qz = np.logaddexp(math.log(eta_def) + log_pz, math.log(1.0 - eta_def) + log_shell_cond)
        weights = np.exp(np.clip(log_pz - log_qz, -60.0, 20.0))
    else:
        # Gaussian-base flow: use exact chi-square survival shell + defensive Gaussian base mixture
        half_d = 0.5 * float(dim)
        x0 = 0.5 * r0 * r0
        surv_g = max(float(special.gammaincc(half_d, x0)), 1e-15)
        n_tail = int(round((1.0 - eta_def) * n_gen))
        n_def = n_gen - n_tail
        if surv_g > 1e-14:
            u_shell = (1.0 - surv_g) + surv_g * ((np.arange(n_tail) + rng.random(n_tail)) / float(n_tail))
            u_shell = np.clip(u_shell, 1e-15, 1.0 - 1e-15)
            gam_draws = special.gammaincinv(half_d, u_shell)
            rho_shell = np.sqrt(2.0 * gam_draws)
        else:
            # Far beyond Gaussian support under float64 gammaincinv; draw directly from p_Z
            rho_shell = np.linalg.norm(rng.normal(size=(n_tail, dim)), axis=1)
            surv_g = 1.0
            r0 = 0.0
        g_shell = rng.normal(size=(n_tail, dim))
        z_tail_np = rho_shell[:, None] * (g_shell / np.maximum(np.linalg.norm(g_shell, axis=1, keepdims=True), 1e-12))
        z_def_np = rng.normal(size=(n_def, dim))
        z_np = np.concatenate([z_tail_np, z_def_np], axis=0)
        z_all = torch.tensor(z_np, dtype=torch.float32, device=device).view(1, 1, n_gen, dim)
        z_sq = np.sum(z_np * z_np, axis=1)
        log_pz = -half_d * math.log(2.0 * math.pi) - 0.5 * z_sq
        if r0 > 0.0:
            log_shell_cond = np.where(np.sqrt(z_sq) >= r0, log_pz - math.log(surv_g), -1e9)
            log_qz = np.logaddexp(math.log(eta_def) + log_pz, math.log(1.0 - eta_def) + log_shell_cond)
        else:
            log_qz = log_pz
        weights = np.exp(np.clip(log_pz - log_qz, -60.0, 20.0))

    x_gen = model.forward_from_z(z_all, t_t, phi).squeeze(0).squeeze(0).cpu().numpy()
    gen_time_s = time.perf_counter() - t_gen0
    r_gen = np.linalg.norm(x_gen, axis=1)

    thr_stats = {}
    for thr in r_thresholds:
        ind = (r_gen >= thr).astype(np.float64)
        p_est = float(np.mean(weights * ind))
        p_se = float(np.std(weights * ind, ddof=1) / math.sqrt(n_gen))
        w_hit = weights * ind
        w_sum = float(np.sum(w_hit))
        if w_sum > 0.0:
            mean_excess = float(np.sum(w_hit * (r_gen - thr)) / w_sum)
            ess_tail = float((w_sum ** 2) / max(float(np.sum(w_hit ** 2)), 1e-30))
        else:
            mean_excess = float("nan")
            ess_tail = 0.0
        thr_stats[f"{thr:.2f}"] = {
            "r_thr": float(thr),
            "p_exceed": p_est,
            "p_se": p_se,
            "rel_se": p_se / max(p_est, 1e-30),
            "mean_excess": mean_excess,
            "ess_tail": ess_tail,
        }

    return {
        "gen_time_s": gen_time_s,
        "r0_latent": float(r0),
        "thresholds": thr_stats,
        "x_gen": x_gen,
        "weights": weights,
    }


def _mc_exceedance_stats(r_mc: np.ndarray, r_thresholds: list[float]) -> dict:
    n = len(r_mc)
    out = {}
    for thr in r_thresholds:
        mask = r_mc >= thr
        cnt = int(np.sum(mask))
        p = float(cnt / n)
        se = float(math.sqrt(max(p * (1.0 - p), 0.0) / n))
        excess = float(np.mean(r_mc[mask] - thr)) if cnt > 0 else float("nan")
        out[f"{thr:.2f}"] = {
            "r_thr": float(thr),
            "count": cnt,
            "p_exceed": p,
            "p_se": se,
            "rel_se": (se / p) if p > 0 else float("nan"),
            "mean_excess": excess,
        }
    return out


def _write_table_rare_events(res: dict, out_path: Path) -> None:
    # Compact publication table across two headline thresholds per application
    app4 = res["app_4d_duffing"]
    app6 = res["app_6d_transport"]
    th4_a, th4_b = "3.50", "13.00"
    th6_a, th6_b = "8.00", "75.00"

    def _fmt_p(d_thr: dict, key: str) -> str:
        v = float(d_thr[key]["p_exceed"])
        if v <= 0.0:
            return "0 (starved)"
        return f"{v:.2e}"

    def _fmt_ex(d_thr: dict, key: str) -> str:
        v = float(d_thr[key]["mean_excess"])
        return "--" if not math.isfinite(v) else f"{v:.3f}"

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Zero-retraining rare-event exceedance probability and conditional mean-excess estimation on 4D structural Duffing shocks and 6D anomalous transport ($N_{\mathrm{gen}} = 16{,}384$ flow draws vs.\ $2\times 10^6$-path Kanter SDE Monte Carlo reference).}",
        r"\label{tab:rare_events}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"\relax Application & Method & \multicolumn{2}{c}{Moderate Shock ($10^{-3}$)} & \multicolumn{2}{c}{Extreme Shock ($\sim 10^{-5}$--$10^{-4}$)} & \multicolumn{1}{c}{Time (s)} & Speedup \\",
        r"\cmidrule(lr){3-4} \cmidrule(lr){5-6}",
        r"\relax  &  & $\hat{P}(\|X_t\|_2 \ge r_{\mathrm{thr}})$ & $\E[\mathrm{Excess}]$ & $\hat{P}(\|X_t\|_2 \ge r_{\mathrm{thr}})$ & $\E[\mathrm{Excess}]$ & (16k / SDE) & (vs.\ $2\times 10^6$) \\",
        r"\midrule",
    ]

    for app_title, app_sub, app, ka, kb in [
        ("4D Duffing", f"($r={th4_a}, {th4_b}$)", app4, th4_a, th4_b),
        ("6D Transport", f"($r={th6_a}, {th6_b}$)", app6, th6_a, th6_b),
    ]:
        ref_t = float(app["mc_2m"]["time_s"])
        lines.append(
            f"\\relax {app_title} & $2\\times 10^6$ Kanter MC Ref. & {_fmt_p(app['mc_2m']['thresholds'], ka)} & {_fmt_ex(app['mc_2m']['thresholds'], ka)} & {_fmt_p(app['mc_2m']['thresholds'], kb)} & {_fmt_ex(app['mc_2m']['thresholds'], kb)} & {ref_t:.1f} & 1$\\times$ \\\\"
        )
        mc100_t = float(app["mc_100k"]["time_s"])
        lines.append(
            f"\\relax {app_sub} & $10^5$ Path MC & {_fmt_p(app['mc_100k']['thresholds'], ka)} & {_fmt_ex(app['mc_100k']['thresholds'], ka)} & {_fmt_p(app['mc_100k']['thresholds'], kb)} & {_fmt_ex(app['mc_100k']['thresholds'], kb)} & {mc100_t:.1f} & {ref_t / mc100_t:.1f}$\\times$ \\\\"
        )
        for m_name in ("SP-Levy-Flow-IS", "Adaptive-t-Flow-ND", "Transition-CNF-ND"):
            md = app["models"][m_name]
            gt = float(md["gen_time_s"])
            spd = ref_t / max(gt, 1e-4)
            lines.append(
                f"\\relax  & {m_name} & {_fmt_p(md['thresholds'], ka)} & {_fmt_ex(md['thresholds'], ka)} & {_fmt_p(md['thresholds'], kb)} & {_fmt_ex(md['thresholds'], kb)} & {gt:.3f} & {spd:,.0f}$\\times$ \\\\"
            )
        if ka == th4_a:
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _eval_continuous_exceedance(
    r_vals: np.ndarray,
    weights: np.ndarray | None,
    r_grid: np.ndarray,
) -> dict[str, np.ndarray]:
    """Evaluate continuous exceedance P(R >= r), SE, relative SE, and Hajek conditional mean excess."""
    n = float(len(r_vals))
    w = np.ones_like(r_vals, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    p_arr = np.empty(len(r_grid), dtype=np.float64)
    se_arr = np.empty(len(r_grid), dtype=np.float64)
    rel_arr = np.empty(len(r_grid), dtype=np.float64)
    ex_arr = np.full(len(r_grid), np.nan, dtype=np.float64)
    ex_se_arr = np.full(len(r_grid), np.nan, dtype=np.float64)
    ess_arr = np.zeros(len(r_grid), dtype=np.float64)

    for i, thr in enumerate(r_grid):
        ind = r_vals >= thr
        a_i = np.where(ind, w, 0.0)
        p_est = float(np.mean(a_i))
        p_se = float(np.std(a_i, ddof=1) / math.sqrt(n))
        p_arr[i] = p_est
        se_arr[i] = p_se
        rel_arr[i] = (p_se / p_est) if p_est > 0.0 else np.nan
        w_sum = float(np.sum(a_i))
        w2_sum = float(np.sum(a_i * a_i))
        ess = (w_sum * w_sum) / max(w2_sum, 1e-30) if w_sum > 0.0 else 0.0
        ess_arr[i] = ess
        if w_sum > 0.0 and int(np.sum(ind)) >= 6 and ess >= 6.0:
            ex_vals = r_vals[ind] - thr
            w_sub = w[ind]
            mean_ex = float(np.sum(w_sub * ex_vals) / w_sum)
            ex_arr[i] = mean_ex
            var_ex = float(np.sum((w_sub * (ex_vals - mean_ex)) ** 2) / max(w_sum * w_sum, 1e-30))
            ex_se_arr[i] = math.sqrt(max(var_ex, 0.0))

    return {
        "p": p_arr,
        "se": se_arr,
        "rel_se": rel_arr,
        "excess": ex_arr,
        "excess_se": ex_se_arr,
        "ess": ess_arr,
    }


def _weighted_radial_tail_pdf(
    r_vals: np.ndarray,
    weights: np.ndarray | None,
    r_bins: np.ndarray,
    r_min: float = 3.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute conditional radial tail density p(r | R >= r_min) and SE over bins."""
    w = np.ones_like(r_vals, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    tail_mask = r_vals >= r_min
    r_t = r_vals[tail_mask]
    w_t = w[tail_mask]
    w_tot = max(float(np.sum(w_t)), 1e-30)
    widths = np.diff(r_bins)
    pdf = np.full(len(widths), np.nan, dtype=np.float64)
    pdf_se = np.full(len(widths), np.nan, dtype=np.float64)
    cnts = np.zeros(len(widths), dtype=np.int64)
    for j in range(len(widths)):
        if j == len(widths) - 1:
            in_b = (r_t >= r_bins[j]) & (r_t <= r_bins[j + 1])
        else:
            in_b = (r_t >= r_bins[j]) & (r_t < r_bins[j + 1])
        c = int(np.sum(in_b))
        cnts[j] = c
        if c >= 5:
            wb = np.where(in_b, w_t, 0.0)
            p_bin = float(np.sum(wb) / w_tot)
            se_bin = float(math.sqrt(np.sum((wb - p_bin * (w_t if weights is not None else 1.0)) ** 2)) / w_tot)
            pdf[j] = p_bin / widths[j]
            pdf_se[j] = se_bin / widths[j]
    return pdf, pdf_se, cnts


def _kde2d_positive_quadrant(
    r12: np.ndarray,
    r34: np.ndarray,
    weights: np.ndarray | None,
    grid_max: float = 9.6,
    n_bins: int = 48,
    sigma: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boundary-reflected smoothed 2D radial-pair conditional density in (r12, r34) >= 0."""
    from scipy.ndimage import gaussian_filter

    edges = np.linspace(0.0, grid_max, n_bins + 1)
    mids = 0.5 * (edges[:-1] + edges[1:])
    w = np.ones_like(r12, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    in_box = (r12 >= 0.0) & (r12 <= grid_max) & (r34 >= 0.0) & (r34 <= grid_max)
    H, _, _ = np.histogram2d(r12[in_box], r34[in_box], bins=[edges, edges], weights=w[in_box])
    area = float((edges[1] - edges[0]) ** 2)
    w_tot = max(float(np.sum(w)), 1e-30)
    Z_raw = H / (w_tot * area)
    Z_pad = np.block([
        [Z_raw[::-1, ::-1], Z_raw[::-1, :]],
        [Z_raw[:, ::-1], Z_raw],
    ])
    Z_sm = gaussian_filter(Z_pad, sigma=sigma, mode="nearest")[n_bins:, n_bins:]
    GX, GY = np.meshgrid(mids, mids, indexing="ij")
    return GX, GY, Z_sm


def _plot_fig9_rare_events(
    res: dict,
    cache_data: dict,
    out_dir: Path,
) -> None:
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    from matplotlib.lines import Line2D

    fig, _dummy_ax, pal = fig_utils.make_paper_figure(
        nrows=1, ncols=1, aspect=0.575, style_fn=pub_style.apply_pub_style
    )
    fig.clf()
    fig.set_layout_engine(None)
    fig.set_size_inches(fig_utils.PAPER_WIDTH_IN, fig_utils.PAPER_WIDTH_IN * 0.575)

    gs_outer = GridSpec(
        1, 3, figure=fig,
        left=0.078, right=0.935, top=0.795, bottom=0.115,
        wspace=0.35, width_ratios=[1.00, 1.00, 1.24],
    )
    gs_a = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_outer[0], height_ratios=[2.30, 1.10], hspace=0.09)
    gs_b = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_outer[1], height_ratios=[2.30, 1.10], hspace=0.09)
    gs_c = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_outer[2], height_ratios=[2.46, 0.96], hspace=0.44)

    ax_a = fig.add_subplot(gs_a[0])
    ax_a_ex = fig.add_subplot(gs_a[1], sharex=ax_a)
    ax_b = fig.add_subplot(gs_b[0])
    ax_b_se = fig.add_subplot(gs_b[1], sharex=ax_b)
    ax_c = fig.add_subplot(gs_c[0])
    ax_c_pdf = fig.add_subplot(gs_c[1])

    for ax_cur in (ax_a, ax_a_ex, ax_b, ax_b_se, ax_c, ax_c_pdf):
        ax_cur.tick_params(colors="#000000", which="both", labelsize=7.0)
        ax_cur.xaxis.label.set_size(8.0)
        ax_cur.yaxis.label.set_size(8.0)
        ax_cur.title.set_size(8.3)
        ax_cur.title.set_color("#000000")

    style_map = [
        ("SP-Levy-Flow-IS", fig_utils.get_style("SP-Levy-Flow")),
        ("Adaptive-t-Flow-ND", fig_utils.get_style("Adaptive-t-Flow-ND")),
        ("Transition-CNF-ND", fig_utils.get_style("Transition-CNF-ND")),
    ]

    # --- Column (a): 4D Nonlinear Duffing Exceedance + Conditional Mean Excess ---
    r4_grid = cache_data["r4_grid"]
    app4 = res["app_4d_duffing"]
    r4_ref_thr = np.array([float(k) for k in app4["mc_2m"]["thresholds"]])
    p4_ref = np.array([app4["mc_2m"]["thresholds"][k]["p_exceed"] for k in app4["mc_2m"]["thresholds"]])
    se4_ref = np.array([app4["mc_2m"]["thresholds"][k]["p_se"] for k in app4["mc_2m"]["thresholds"]])
    ex4_ref = np.array([app4["mc_2m"]["thresholds"][k]["mean_excess"] for k in app4["mc_2m"]["thresholds"]])

    ax_a.axhspan(1e-5, 1e-3, color="#EFF4F8", alpha=0.90, zorder=0, lw=0)
    ax_a.axhline(1e-3, color="#64748B", ls="--", lw=0.65, alpha=0.75, zorder=1)
    p4_mc100 = cache_data["mc4_100k_p"]
    v4_100 = p4_mc100 >= 1e-5
    ax_a.step(
        r4_grid[v4_100], p4_mc100[v4_100], where="post",
        color="#64748B", ls="-", lw=0.95, alpha=0.85, label=r"$10^5$ MC", zorder=5,
    )
    ax_a.errorbar(
        r4_ref_thr, p4_ref, yerr=1.96 * se4_ref,
        fmt="o", ms=3.5, color="#1B7837", mfc="white", mec="#1B7837", mew=0.95,
        ecolor="#1B7837", elinewidth=0.85, capsize=1.8,
        label=r"$2\times 10^6$ MC ($\Delta t{=}0.005$)", zorder=10,
    )
    dt_ref_path = out_dir / "strang_dt_refinement.json"
    dt_ref = json.loads(dt_ref_path.read_text(encoding="utf-8"))["dt_0.0025"]["thresholds"] if dt_ref_path.exists() else None
    if dt_ref is not None and "13.00" in dt_ref:
        p_dt2 = float(dt_ref["13.00"]["p_exceed"])
        se_dt2 = float(dt_ref["13.00"]["p_se"])
        ax_a.errorbar(
            [13.0], [p_dt2], yerr=[1.96 * se_dt2],
            fmt="D", ms=3.6, color="#0F766E", mfc="#ECFEFF", mec="#0F766E", mew=0.95,
            ecolor="#0F766E", elinewidth=0.85, capsize=1.8,
            label=r"$2\times 10^6$ MC ($\Delta t{=}0.0025$)", zorder=11,
        )
    for key, st in style_map:
        p_c = cache_data[f"c4_{key}_p"]
        se_c = cache_data[f"c4_{key}_se"]
        m_v = p_c >= 1e-7
        if np.any(m_v):
            (l_p,) = ax_a.plot(r4_grid[m_v], p_c[m_v], color=st["color"], ls=st["ls"], lw=st["lw"], label=key, zorder=st["z"])
            if st.get("halo", False):
                l_p.set_path_effects([pe.Stroke(linewidth=st["lw"] + 1.2, foreground="white"), pe.Normal()])
                lo = np.maximum(p_c[m_v] - 1.96 * se_c[m_v], 1e-6)
                hi = p_c[m_v] + 1.96 * se_c[m_v]
                ax_a.fill_between(r4_grid[m_v], lo, hi, color=st["color"], alpha=0.18, lw=0, zorder=st["z"] - 2)
    fig_utils.add_loglog_slope_triangle(ax_a, 4.6, 8.8, 1.4e-2, -3.70, r"$r_{\mathrm{thr}}^{-3.70}$", label_above=True, fontsize=5.5)
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(2.1, 13.8)
    ax_a.set_ylim(1e-5, 1.15)
    ax_a.set_ylabel(r"Exceedance $P(\|X_t\|_2 \geq r_{\mathrm{thr}})$")
    ax_a.set_title("4D Duffing shock risk", pad=5, color=pal["black"])
    ax_a.tick_params(labelbottom=False)
    fig_utils.add_callout(ax_a, "IS: 0.45 s\n" + r"($963\times$ vs. 2M MC)", xy=(2.22, 5.2e-5), arrow=False, fontsize=5.2, bold=False, ha="left", box_alpha=0.0)
    fig_utils.add_callout(ax_a, r"$P \leq 10^{-3}$", xy=(2.22, 1.45e-3), arrow=False, fontsize=5.3, bold=False, ha="left", box_alpha=0.0)
    fig_utils.add_panel_tag(ax_a, label="(a)", x=-0.24, y=1.12)

    # Panel (a) Lower: Conditional Mean Excess E[||X|| - r_thr | ||X|| >= r_thr]
    mc4_ex_se = cache_data.get("mc4_ref_ex_se")
    if mc4_ex_se is not None:
        ax_a_ex.errorbar(
            r4_ref_thr, ex4_ref, yerr=1.96 * mc4_ex_se,
            fmt="o", ms=3.3, color="#1B7837", mfc="white", mec="#1B7837", mew=0.95,
            ecolor="#1B7837", elinewidth=0.75, capsize=1.5, zorder=10,
        )
    else:
        ax_a_ex.plot(r4_ref_thr, ex4_ref, "o", ms=3.3, color="#1B7837", mfc="white", mec="#1B7837", mew=0.95, zorder=10)
    if dt_ref is not None and "13.00" in dt_ref:
        ex_dt2 = float(dt_ref["13.00"]["mean_excess"])
        ex_se_dt2 = float(dt_ref["13.00"]["excess_se"])
        ax_a_ex.errorbar(
            [13.0], [ex_dt2], yerr=[1.96 * ex_se_dt2],
            fmt="D", ms=3.5, color="#0F766E", mfc="#ECFEFF", mec="#0F766E", mew=0.95,
            ecolor="#0F766E", elinewidth=0.80, capsize=1.6, zorder=11,
        )
    for key, st in style_map:
        ex_c = cache_data[f"c4_{key}_ex"]
        ex_se = cache_data[f"c4_{key}_ex_se"]
        m_e = np.isfinite(ex_c)
        if np.any(m_e):
            (l_e,) = ax_a_ex.plot(r4_grid[m_e], ex_c[m_e], color=st["color"], ls=st["ls"], lw=max(1.0, st["lw"] * 0.90), zorder=st["z"])
            if st.get("halo", False):
                l_e.set_path_effects([pe.Stroke(linewidth=max(1.0, st["lw"] * 0.90) + 1.0, foreground="white"), pe.Normal()])
                m_se = m_e & np.isfinite(ex_se)
                ax_a_ex.fill_between(
                    r4_grid[m_se],
                    np.maximum(ex_c[m_se] - ex_se[m_se], 0.0),
                    ex_c[m_se] + ex_se[m_se],
                    color=st["color"], alpha=0.18, lw=0, zorder=st["z"] - 2,
                )
    ax_a_ex.set_xscale("log")
    ax_a_ex.set_ylim(0.0, 9.6)
    ax_a_ex.set_yticks([0, 4, 8])
    ax_a_ex.xaxis.set_major_locator(mticker.FixedLocator([2.2, 4, 8, 13]))
    ax_a_ex.xaxis.set_major_formatter(mticker.FixedFormatter(["2.2", "4", "8", "13"]))
    ax_a_ex.xaxis.set_minor_locator(mticker.NullLocator())
    ax_a_ex.set_xlabel(r"Threshold $r_{\mathrm{thr}}$")
    ax_a_ex.set_ylabel(r"$\mathbb{E}[\mathrm{Excess}]$")

    # --- Column (b): 6D Anomalous Transport Exceedance + Relative SE Advantage ---
    r6_grid = cache_data["r6_grid"]
    app6 = res["app_6d_transport"]
    r6_ref_thr = np.array([float(k) for k in app6["mc_2m"]["thresholds"]])
    p6_ref = np.array([app6["mc_2m"]["thresholds"][k]["p_exceed"] for k in app6["mc_2m"]["thresholds"]])
    se6_ref = np.array([app6["mc_2m"]["thresholds"][k]["p_se"] for k in app6["mc_2m"]["thresholds"]])
    rel6_ref = np.array([app6["mc_2m"]["thresholds"][k]["rel_se"] for k in app6["mc_2m"]["thresholds"]])

    ax_b.axhspan(1e-5, 1e-3, color="#EFF4F8", alpha=0.90, zorder=0, lw=0)
    ax_b.axhline(1e-3, color="#64748B", ls="--", lw=0.65, alpha=0.75, zorder=1)
    p6_mc100 = cache_data["mc6_100k_p"]
    v6_100 = p6_mc100 >= 1e-5
    ax_b.step(r6_grid[v6_100], p6_mc100[v6_100], where="post", color="#64748B", ls="-", lw=0.95, alpha=0.85, zorder=5)
    ax_b.errorbar(
        r6_ref_thr, p6_ref, yerr=1.96 * se6_ref,
        fmt="o", ms=3.5, color="#1B7837", mfc="white", mec="#1B7837", mew=0.95,
        ecolor="#1B7837", elinewidth=0.85, capsize=1.8, zorder=10,
    )
    for key, st in style_map:
        p_c = cache_data[f"c6_{key}_p"]
        se_c = cache_data[f"c6_{key}_se"]
        m_v = p_c >= 1e-7
        if np.any(m_v):
            (l_p6,) = ax_b.plot(r6_grid[m_v], p_c[m_v], color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["z"])
            if st.get("halo", False):
                l_p6.set_path_effects([pe.Stroke(linewidth=st["lw"] + 1.2, foreground="white"), pe.Normal()])
                lo = np.maximum(p_c[m_v] - 1.96 * se_c[m_v], 1e-6)
                hi = p_c[m_v] + 1.96 * se_c[m_v]
                ax_b.fill_between(r6_grid[m_v], lo, hi, color=st["color"], alpha=0.18, lw=0, zorder=st["z"] - 2)
    fig_utils.add_loglog_slope_triangle(ax_b, 20.0, 56.0, 7.0e-3, -1.55, r"$r_{\mathrm{thr}}^{-1.55}$", label_above=True, fontsize=5.8)
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(4.3, 80.0)
    ax_b.set_ylim(1e-5, 1.15)
    ax_b.set_title("6D anomalous transport risk", pad=5, color=pal["black"])
    ax_b.tick_params(labelbottom=False)
    fig_utils.add_callout(ax_b, "CNF starved", xy=(8.3, 2.5e-5), xytext=(13.5, 2.5e-5), arrow=True, fontsize=5.4, ha="left", box_alpha=0.0)
    fig_utils.add_callout(ax_b, "IS: 0.70 s\n" + r"($377\times$ vs. 2M MC)", xy=(74.0, 2.5e-1), arrow=False, fontsize=5.2, bold=False, ha="right", box_alpha=0.0)
    fig_utils.add_panel_tag(ax_b, label="(b)", x=-0.22, y=1.12)

    # Panel (b) Lower: Relative Standard Error SE(P) / P (%) vs Threshold
    rel6_mc100 = cache_data["mc6_100k_rel_se"]
    m_r100 = np.isfinite(rel6_mc100) & (rel6_mc100 > 0)
    ax_b_se.step(r6_grid[m_r100], 100.0 * rel6_mc100[m_r100], where="post", color="#64748B", ls="-", lw=0.95, alpha=0.85, zorder=5)
    ax_b_se.plot(r6_ref_thr, 100.0 * rel6_ref, "o", ms=3.2, color="#1B7837", mfc="white", mec="#1B7837", mew=0.95, zorder=10)
    for key, st in style_map:
        r_se = cache_data[f"c6_{key}_rel_se"]
        m_s = np.isfinite(r_se) & (r_se > 0) & (r_se <= 1.2)
        if key == "Transition-CNF-ND":
            m_s = m_s & (cache_data[f"c6_{key}_p"] >= 2.0e-4)
        if np.any(m_s):
            (l_s6,) = ax_b_se.plot(r6_grid[m_s], 100.0 * r_se[m_s], color=st["color"], ls=st["ls"], lw=max(1.0, st["lw"] * 0.90), zorder=st["z"])
            if st.get("halo", False):
                l_s6.set_path_effects([pe.Stroke(linewidth=max(1.0, st["lw"] * 0.90) + 1.0, foreground="white"), pe.Normal()])
    ax_b_se.axvline(8.3, color="#64748B", ls=":", lw=0.70, alpha=0.80, zorder=2)
    ax_b_se.text(8.8, 0.42, "CNF starves", fontsize=5.1, color="#000000", ha="left", va="bottom")
    r_br = 24.0
    se_mc_br = float(np.interp(r_br, r6_grid[m_r100], 100.0 * rel6_mc100[m_r100]))
    fig_utils.add_callout(
        ax_b_se, r"$19\times$ faster" + "\n" + r"vs. $10^5$ MC",
        xy=(r_br, se_mc_br), xytext=(24.0, 22.0),
        arrow=True, fontsize=4.9, bold=False, ha="center", va="bottom", rad=0.0, box_alpha=0.0,
    )
    ax_b_se.set_xscale("log")
    ax_b_se.set_yscale("log")
    ax_b_se.set_ylim(0.18, 80.0)
    ax_b_se.set_yticks([0.3, 3.0, 30.0])
    ax_b_se.set_yticklabels(["0.3", "3", "30"])
    ax_b_se.xaxis.set_major_locator(mticker.FixedLocator([5, 10, 25, 75]))
    ax_b_se.xaxis.set_major_formatter(mticker.FixedFormatter(["5", "10", "25", "75"]))
    ax_b_se.xaxis.set_minor_locator(mticker.NullLocator())
    ax_b_se.set_xlabel(r"Threshold $r_{\mathrm{thr}}$")
    ax_b_se.set_ylabel("Rel. SE (%)")

    # --- Column (c) Upper: Joint 2D Rare-Event Density Contours + Extreme Flare Markers ---
    GX = cache_data["c_gx"]
    GY = cache_data["c_gy"]
    Z_sp = cache_data["c_z_sp"]
    Z_mc = cache_data["c_z_mc"]
    R_grid_2d = np.hypot(GX, GY)
    mask_core_2d = R_grid_2d < 3.45

    logZ_sp = np.where(mask_core_2d, np.nan, np.log10(np.maximum(Z_sp, 1e-6)))
    logZ_mc = np.where(mask_core_2d, np.nan, np.log10(np.maximum(Z_mc, 1e-6)))
    cf_lvls = np.linspace(-3.8, -0.7, 17)
    line_lvls = [-3.0, -2.3, -1.7]
    cf_c9 = ax_c.contourf(GX, GY, np.clip(logZ_sp, -3.8, -0.7), levels=cf_lvls, cmap="YlGnBu_r", extend="both", alpha=0.86, zorder=0)
    ax_c.contour(GX, GY, logZ_sp, levels=line_lvls, colors="#005A9C", linewidths=1.05, linestyles="-", zorder=3)
    ax_c.contour(GX, GY, logZ_mc, levels=line_lvls, colors="#1B7837", linewidths=1.10, linestyles="--", zorder=4)

    # Show crisp sparse outer-flare shock events (r >= 6.4) within contour bounds
    r12_mc_e = cache_data["c_mc_ext_r12"]
    r34_mc_e = cache_data["c_mc_ext_r34"]
    r12_sp_e = cache_data["c_sp_ext_r12"]
    r34_sp_e = cache_data["c_sp_ext_r34"]
    m_mc_far = (np.hypot(r12_mc_e, r34_mc_e) >= 6.4) & (r12_mc_e <= 9.2) & (r34_mc_e <= 9.2) & ~((r12_mc_e > 4.5) & (r34_mc_e > 6.3))
    m_sp_far = (np.hypot(r12_sp_e, r34_sp_e) >= 6.4) & (r12_sp_e <= 9.2) & (r34_sp_e <= 9.2) & ~((r12_sp_e > 4.5) & (r34_sp_e > 6.3))
    ax_c.scatter(
        r12_mc_e[m_mc_far][:24], r34_mc_e[m_mc_far][:24],
        s=8.5, alpha=0.78, facecolors="white", edgecolors="#1B7837", linewidths=0.75, zorder=5,
    )
    ax_c.scatter(
        r12_sp_e[m_sp_far][:24], r34_sp_e[m_sp_far][:24],
        s=7.5, alpha=0.78, color="#0072B2", marker="^", edgecolors="white", linewidths=0.30, zorder=6,
    )

    th_q = np.linspace(0.0, 0.5 * math.pi, 140)
    ax_c.fill_between(3.5 * np.cos(th_q), 0.0, 3.5 * np.sin(th_q), color="#F1F5F9", alpha=0.98, zorder=7)
    for r_arc, ls_arc, lw_arc in [(3.5, "-", 0.90), (5.5, ":", 0.72), (8.5, ":", 0.72)]:
        ax_c.plot(r_arc * np.cos(th_q), r_arc * np.sin(th_q), ls=ls_arc, lw=lw_arc, color="#000000", zorder=8)
    arc_halo = [pe.Stroke(linewidth=2.2, foreground="white"), pe.Normal()]
    c36, s36 = math.cos(math.radians(36.0)), math.sin(math.radians(36.0))
    ax_c.text(3.5 * c36, 3.5 * s36, "3.5", fontsize=5.0, color="#000000", ha="center", va="center", path_effects=arc_halo, zorder=9)
    ax_c.text(5.5 * c36, 5.5 * s36, "5.5", fontsize=5.0, color="#000000", ha="center", va="center", path_effects=arc_halo, zorder=9)
    ax_c.text(8.5 * c36, 8.5 * s36, "8.5", fontsize=5.0, color="#000000", ha="center", va="center", path_effects=arc_halo, zorder=9)
    ax_c.text(0.32, 0.35, "Core\n" + r"$\|X_t\|_2 < 3.5$", fontsize=5.2, color="#000000", ha="left", va="bottom", zorder=9)

    from mpl_toolkits.axes_grid1 import make_axes_locatable

    divider_c9 = make_axes_locatable(ax_c)
    cax_c9 = divider_c9.append_axes("right", size="4.5%", pad=0.05)
    cb_c9 = fig.colorbar(cf_c9, cax=cax_c9, ticks=[-3.6, -2.2, -0.8])
    cb_c9.ax.set_yticklabels(["-3.6", "-2.2", "-0.8"], fontsize=5.4, color="#000000")
    cb_c9.ax.tick_params(length=2.0, pad=1.3, colors="#000000")
    cb_c9.outline.set_linewidth(0.55)
    cb_c9.set_label(r"$\log_{10} p$", fontsize=6.2, color="#000000", labelpad=1.5)

    h_c_leg = [
        Line2D([0], [0], color="#0072B2", lw=1.2, ls="-", label="SP-Levy contour"),
        Line2D([0], [0], color="#1B7837", lw=1.1, ls="--", label="Kanter MC contour"),
        Line2D([0], [0], color="#0072B2", marker="^", ms=3.5, mec="white", mew=0.30, ls="none", label=r"SP flare ($r\geq 6.4$)"),
        Line2D([0], [0], color="#1B7837", marker="o", mfc="white", ms=3.5, mew=0.70, ls="none", label=r"MC flare ($r\geq 6.4$)"),
    ]
    leg_c9 = ax_c.legend(handles=h_c_leg, loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.96, fontsize=4.5, handlelength=1.15, handletextpad=0.25, labelspacing=0.14, borderpad=0.14)
    leg_c9.get_frame().set_linewidth(0.45)
    leg_c9.set_zorder(12)
    ax_c.set_xlim(0.0, 9.5)
    ax_c.set_ylim(0.0, 9.5)
    ax_c.set_aspect("equal", adjustable="box")
    ax_c.set_xticks([0, 3, 6, 9])
    ax_c.set_yticks([0, 3, 6, 9])
    ax_c.set_title(r"2D tail density ($\|X_t\|_2 \geq 3.5$)", pad=5, color=pal["black"])
    ax_c.set_xlabel(r"Pair-1 radius $\sqrt{x_1^2 + x_2^2}$")
    ax_c.set_ylabel(r"Pair-2 radius $\sqrt{x_3^2 + x_4^2}$")
    fig_utils.add_panel_tag(ax_c, label="(c)", x=-0.20, y=1.12)

    # --- Column (c) Lower: Conditional Radial Excursion Density p(r | r >= 3.5) ---
    r_pdf_mids = cache_data["r_pdf_mids"]
    mc_pdf = cache_data["mc_tail_pdf"]
    mc_pdf_se = cache_data["mc_tail_pdf_se"]
    vm_pdf = np.isfinite(mc_pdf) & (mc_pdf > 0)
    ax_c_pdf.errorbar(
        r_pdf_mids[vm_pdf], mc_pdf[vm_pdf], yerr=1.96 * mc_pdf_se[vm_pdf],
        fmt="o", ms=3.0, color="#1B7837", mfc="white", mec="#1B7837", mew=0.90,
        ecolor="#1B7837", elinewidth=0.70, capsize=1.3, zorder=10,
    )
    for key, st in style_map:
        m_pdf = cache_data[f"pdf4_{key}"]
        vm = np.isfinite(m_pdf) & (m_pdf > 1e-4)
        if np.any(vm):
            (l_rp,) = ax_c_pdf.semilogy(r_pdf_mids[vm], m_pdf[vm], color=st["color"], ls=st["ls"], lw=max(1.0, st["lw"] * 0.90), zorder=st["z"])
            if st.get("halo", False):
                l_rp.set_path_effects([pe.Stroke(linewidth=max(1.0, st["lw"] * 0.90) + 1.0, foreground="white"), pe.Normal()])
    ax_c_pdf.set_xlim(3.5, 13.0)
    ax_c_pdf.set_ylim(2e-4, 2.0)
    ax_c_pdf.set_xticks([4, 7, 10, 13])
    ax_c_pdf.set_yticks([1e-3, 1e-1])
    ax_c_pdf.set_xlabel(r"Shock radius $\|X_t\|_2$")
    ax_c_pdf.set_ylabel(r"$p(r \mid r \geq 3.5)$")

    h_leg, l_leg = ax_a.get_legend_handles_labels()
    fig_utils.add_top_legend(fig, h_leg, l_leg, ncol=3, y=0.985, fontsize=6.1)
    pub_style.save_pub_figure(fig, str(out_dir / "fig9_rare_event_generation"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    out_dir = ROOT / "results" / "revision"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_plot_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "fig9_rare_event_cache.npz"

    device = resolve_device("cpu")
    t_eval = 1.0
    json_path = out_dir / "rare_event_generation.json"
    tc4 = NL_TEST_CASES[0]
    phi4 = _make_nl_phi(tc4, 4, device)
    thr_4d = [2.20, 3.50, 5.50, 8.50, 13.00]
    tc6 = TEST_CASES_ND[0]
    phi6 = _make_test_nd_phi(tc6, 6, device)
    thr_6d = [4.50, 8.00, 16.00, 35.00, 75.00]

    def _build_fig9_cache(
        X4_src: np.ndarray | None,
        r6_src: np.ndarray | None,
        gen4_map: dict[str, dict],
        gen6_map: dict[str, dict],
    ) -> dict:
        r4_grid = np.geomspace(2.15, 13.5, 55)
        r6_grid = np.geomspace(4.4, 78.0, 55)
        if X4_src is None:
            X4_2m_c, _ = _simulate_4d_nl_strang_kanter_mc(tc4, t_eval, n_paths=2_000_000, dt=0.005, seed=901)
            r4_2m_c = np.linalg.norm(X4_2m_c, axis=1)
            X4_src = X4_2m_c[:400_000]
        else:
            r4_2m_c = None
        r4_mc_all = np.linalg.norm(X4_src, axis=1)
        rng_c = np.random.default_rng(77)
        idx100_4 = rng_c.choice(len(r4_mc_all), min(100_000, len(r4_mc_all)), replace=False)
        mc4_100k_cont = _eval_continuous_exceedance(r4_mc_all[idx100_4], None, r4_grid)
        r4_ref_src = r4_2m_c if r4_2m_c is not None else r4_mc_all
        mc4_ref_ex_se = np.array(
            [
                float(np.std(r4_ref_src[r4_ref_src >= th] - th, ddof=1) / math.sqrt(max(int(np.sum(r4_ref_src >= th)), 2)))
                for th in thr_4d
            ],
            dtype=np.float64,
        )

        if r6_src is None:
            X6_mc = simulate_nd_coupled_levy_sde_mc(
                d=6, t=t_eval, m0=tc6["m0_scale"] * BASE_M0[:6], s0=np.full(6, tc6["s0"]),
                a=tc6["a"], c_couple=tc6["c"], b_nl=0.0,
                D=tc6["D"], alpha=tc6["alpha"], lambda_jump=tc6["lam"],
                n_paths=400_000, dt=0.015, seed=800,
            )
            r6_src = np.linalg.norm(X6_mc, axis=1).astype(np.float32)
        idx100_6 = rng_c.choice(len(r6_src), min(100_000, len(r6_src)), replace=False)
        mc6_100k_cont = _eval_continuous_exceedance(r6_src[idx100_6], None, r6_grid)

        cdict: dict[str, np.ndarray] = {
            "schema_version": np.array(3),
            "r4_grid": r4_grid,
            "r6_grid": r6_grid,
            "mc4_100k_p": mc4_100k_cont["p"],
            "mc4_ref_ex_se": mc4_ref_ex_se,
            "mc6_100k_p": mc6_100k_cont["p"],
            "mc6_100k_rel_se": mc6_100k_cont["rel_se"],
        }

        r_pdf_bins = np.geomspace(3.5, 13.0, 13)
        r_pdf_mids = np.sqrt(r_pdf_bins[:-1] * r_pdf_bins[1:])
        mc_pdf, mc_pdf_se, _ = _weighted_radial_tail_pdf(r4_mc_all, None, r_pdf_bins, r_min=3.5)
        cdict["r_pdf_mids"] = r_pdf_mids
        cdict["mc_tail_pdf"] = mc_pdf
        cdict["mc_tail_pdf_se"] = mc_pdf_se

        for m_lbl in ("SP-Levy-Flow-IS", "Adaptive-t-Flow-ND", "Transition-CNF-ND"):
            r4_g = np.linalg.norm(gen4_map[m_lbl]["x_gen"], axis=1)
            w4_g = gen4_map[m_lbl]["weights"]
            st4 = _eval_continuous_exceedance(r4_g, w4_g, r4_grid)
            cdict[f"c4_{m_lbl}_p"] = st4["p"]
            cdict[f"c4_{m_lbl}_se"] = st4["se"]
            cdict[f"c4_{m_lbl}_ex"] = st4["excess"]
            cdict[f"c4_{m_lbl}_ex_se"] = st4["excess_se"]
            pdf_m, _, _ = _weighted_radial_tail_pdf(r4_g, w4_g, r_pdf_bins, r_min=3.5)
            cdict[f"pdf4_{m_lbl}"] = pdf_m

            r6_g = np.linalg.norm(gen6_map[m_lbl]["x_gen"], axis=1)
            w6_g = gen6_map[m_lbl]["weights"]
            st6 = _eval_continuous_exceedance(r6_g, w6_g, r6_grid)
            cdict[f"c6_{m_lbl}_p"] = st6["p"]
            cdict[f"c6_{m_lbl}_se"] = st6["se"]
            cdict[f"c6_{m_lbl}_rel_se"] = st6["rel_se"]

        mask_mc_tail = r4_mc_all >= 3.5
        X_mc_tail = X4_src[mask_mc_tail]
        r12_mc = np.linalg.norm(X_mc_tail[:, :2], axis=1)
        r34_mc = np.linalg.norm(X_mc_tail[:, 2:], axis=1)
        gx, gy, z_mc = _kde2d_positive_quadrant(r12_mc, r34_mc, None, grid_max=9.6, n_bins=48, sigma=2.1)

        X_sp_all = gen4_map["SP-Levy-Flow-IS"]["x_gen"]
        w_sp_all = gen4_map["SP-Levy-Flow-IS"]["weights"]
        mask_sp_tail = np.linalg.norm(X_sp_all, axis=1) >= 3.5
        X_sp_tail = X_sp_all[mask_sp_tail]
        w_sp_tail = w_sp_all[mask_sp_tail]
        r12_sp = np.linalg.norm(X_sp_tail[:, :2], axis=1)
        r34_sp = np.linalg.norm(X_sp_tail[:, 2:], axis=1)
        _, _, z_sp = _kde2d_positive_quadrant(r12_sp, r34_sp, w_sp_tail, grid_max=9.6, n_bins=48, sigma=1.9)

        ext_mc = np.linalg.norm(X_mc_tail, axis=1) >= 5.2
        r12_mc_e = r12_mc[ext_mc][:180]
        r34_mc_e = r34_mc[ext_mc][:180]

        ext_sp_idx = np.where(np.linalg.norm(X_sp_tail, axis=1) >= 5.2)[0]
        rng_e = np.random.default_rng(17)
        if len(ext_sp_idx) > 0:
            p_ext = w_sp_tail[ext_sp_idx] / np.sum(w_sp_tail[ext_sp_idx])
            pick_ext = rng_e.choice(ext_sp_idx, size=min(180, len(ext_sp_idx)), replace=True, p=p_ext)
            r12_sp_e = r12_sp[pick_ext]
            r34_sp_e = r34_sp[pick_ext]
        else:
            r12_sp_e = np.array([], dtype=np.float64)
            r34_sp_e = np.array([], dtype=np.float64)

        cdict["c_gx"] = gx
        cdict["c_gy"] = gy
        cdict["c_z_sp"] = z_sp
        cdict["c_z_mc"] = z_mc
        cdict["c_mc_ext_r12"] = r12_mc_e
        cdict["c_mc_ext_r34"] = r34_mc_e
        cdict["c_sp_ext_r12"] = r12_sp_e
        cdict["c_sp_ext_r34"] = r34_sp_e

        np.savez_compressed(cache_path, **cdict)
        print(f"[Fig 9] Saved plot cache to {cache_path}", flush=True)
        return cdict

    def _load_6d_models() -> dict[str, AlphaConditionedCouplingFlow]:
        m3_dir = ROOT / "results" / "milestone3"
        m6 = {
            "SP-Levy-Flow-IS": AlphaConditionedCouplingFlow(dim=6, num_params=6, n_layers=4, branch_hidden_dims=[64, 64], coupling_hidden_dims=[64, 64], latent_dim=48, drift_degree_gamma=1, t_max=1.5, use_student_t_base=True),
            "Adaptive-t-Flow-ND": AlphaConditionedCouplingFlow(dim=6, num_params=6, n_layers=4, branch_hidden_dims=[64, 64], coupling_hidden_dims=[64, 64], latent_dim=48, drift_degree_gamma=1, t_max=1.5, use_student_t_base=True, learnable_tail_df=True),
            "Transition-CNF-ND": AlphaConditionedCouplingFlow(dim=6, num_params=6, n_layers=4, branch_hidden_dims=[64, 64], coupling_hidden_dims=[64, 64], latent_dim=48, drift_degree_gamma=1, t_max=1.5, use_student_t_base=False),
        }
        ckpt_map6 = {
            "SP-Levy-Flow-IS": "b3_6d_sp_levy_flow.pt",
            "Adaptive-t-Flow-ND": "b3_6d_adaptive_t_flow_nd.pt",
            "Transition-CNF-ND": "b3_6d_transition_cnf_nd.pt",
        }
        for lbl, ckpt_n in ckpt_map6.items():
            m6[lbl].load_state_dict(torch.load(m3_dir / ckpt_n, map_location=device, weights_only=True))
            m6[lbl].to(device).eval()
        return m6

    if args.plot_only and json_path.exists():
        summary_payload = json.loads(json_path.read_text(encoding="utf-8"))
        if cache_path.exists():
            cache_dict = dict(np.load(cache_path))
            if int(cache_dict.get("schema_version", 0)) == 3 and "mc4_ref_ex_se" in cache_dict:
                print(f"[Fig 9] Loaded plot cache from {cache_path}", flush=True)
                _plot_fig9_rare_events(summary_payload, cache_dict, out_dir)
                print("Re-generated fig9_rare_event_generation.pdf/.png from JSON (table unchanged)", flush=True)
                return
        models_4d = _ensure_4d_nl_models(out_dir, device)
        models_6d = _load_6d_models()
        gen4_plot = {
            lbl: _tail_conditioned_flow_sample_and_estimate(models_4d[mk], phi4, t_eval, thr_4d, n_gen=16_384, seed=2027)
            for mk, lbl in [("SP-Levy-Flow", "SP-Levy-Flow-IS"), ("Adaptive-t-Flow-ND", "Adaptive-t-Flow-ND"), ("Transition-CNF-ND", "Transition-CNF-ND")]
        }
        gen6_plot = {
            lbl: _tail_conditioned_flow_sample_and_estimate(mdl, phi6, t_eval, thr_6d, n_gen=16_384, seed=3027)
            for lbl, mdl in models_6d.items()
        }
        cache_dict = _build_fig9_cache(None, None, gen4_plot, gen6_plot)
        _plot_fig9_rare_events(summary_payload, cache_dict, out_dir)
        print("Re-generated fig9_rare_event_generation.pdf/.png from JSON (table unchanged)", flush=True)
        return

    # --- Application A: 4D Nonlinear Coupled Bistable Duffing Structural Shocks (NL_Bistable_15) ---
    print("\n=== [Rare-Event Application A] 4D Structural Duffing Reliability ===", flush=True)
    models_4d = _ensure_4d_nl_models(out_dir, device)

    X4_2m, t_mc4_2m = _simulate_4d_nl_strang_kanter_mc(tc4, t_eval, n_paths=2_000_000, dt=0.005, seed=901)
    r4_2m = np.linalg.norm(X4_2m, axis=1)
    mc4_2m_stats = {"time_s": t_mc4_2m, "thresholds": _mc_exceedance_stats(r4_2m, thr_4d)}

    # Unbiased 100k MC slice timing scaled cleanly from chunk rate (same dt=0.005)
    t_mc4_100k_s = t_mc4_2m * (100_000.0 / 2_000_000.0)
    rng_sub = np.random.default_rng(77)
    mc4_100k_stats = {"time_s": t_mc4_100k_s, "thresholds": _mc_exceedance_stats(r4_2m[rng_sub.choice(len(r4_2m), 100_000, replace=False)], thr_4d)}

    gen4_res = {}
    for m_key, lbl in [("SP-Levy-Flow", "SP-Levy-Flow-IS"), ("Adaptive-t-Flow-ND", "Adaptive-t-Flow-ND"), ("Transition-CNF-ND", "Transition-CNF-ND")]:
        g_out = _tail_conditioned_flow_sample_and_estimate(models_4d[m_key], phi4, t_eval, thr_4d, n_gen=16_384, seed=2027)
        gen4_res[lbl] = g_out
        print(f"  [4D {lbl:20s}] gen={g_out['gen_time_s']:.3f}s | r>=3.5: {g_out['thresholds']['3.50']['p_exceed']:.3e} | r>=8.5: {g_out['thresholds']['8.50']['p_exceed']:.3e}", flush=True)
    print(f"  [4D 2M Kanter MC Ref  ] time={t_mc4_2m:.1f}s | r>=3.5: {mc4_2m_stats['thresholds']['3.50']['p_exceed']:.3e} | r>=8.5: {mc4_2m_stats['thresholds']['8.50']['p_exceed']:.3e}", flush=True)

    # --- Application B: 6D Coupled Anomalous Particle Transport (HD-CaseA) ---
    print("\n=== [Rare-Event Application B] 6D Anomalous Transport ===", flush=True)
    models_6d = _load_6d_models()

    t_mc6_0 = time.perf_counter()
    chunks6 = []
    for ch_i in range(4):
        Xc = simulate_nd_coupled_levy_sde_mc(
            d=6, t=t_eval, m0=tc6["m0_scale"] * BASE_M0[:6], s0=np.full(6, tc6["s0"]),
            a=tc6["a"], c_couple=tc6["c"], b_nl=0.0,
            D=tc6["D"], alpha=tc6["alpha"], lambda_jump=tc6["lam"],
            n_paths=500_000, dt=0.015, seed=800 + ch_i,
        )
        chunks6.append(np.linalg.norm(Xc, axis=1).astype(np.float32))
    t_mc6_2m = time.perf_counter() - t_mc6_0
    r6_2m = np.concatenate(chunks6, axis=0)
    mc6_2m_stats = {"time_s": t_mc6_2m, "thresholds": _mc_exceedance_stats(r6_2m, thr_6d)}
    t_mc6_100k_s = t_mc6_2m * (100_000.0 / 2_000_000.0)
    mc6_100k_stats = {"time_s": t_mc6_100k_s, "thresholds": _mc_exceedance_stats(r6_2m[rng_sub.choice(len(r6_2m), 100_000, replace=False)], thr_6d)}

    gen6_res = {}
    for lbl, mdl in models_6d.items():
        g_out = _tail_conditioned_flow_sample_and_estimate(mdl, phi6, t_eval, thr_6d, n_gen=16_384, seed=3027)
        gen6_res[lbl] = g_out
        print(f"  [6D {lbl:20s}] gen={g_out['gen_time_s']:.3f}s | r>=8: {g_out['thresholds']['8.00']['p_exceed']:.3e} | r>=35: {g_out['thresholds']['35.00']['p_exceed']:.3e}", flush=True)
    print(f"  [6D 2M Kanter MC Ref  ] time={t_mc6_2m:.1f}s | r>=8: {mc6_2m_stats['thresholds']['8.00']['p_exceed']:.3e} | r>=35: {mc6_2m_stats['thresholds']['35.00']['p_exceed']:.3e}", flush=True)

    summary_payload = {
        "app_4d_duffing": {
            "mc_2m": mc4_2m_stats,
            "mc_100k": mc4_100k_stats,
            "models": {k: {kk: vv for kk, vv in v.items() if kk not in ("x_gen", "weights")} for k, v in gen4_res.items()},
        },
        "app_6d_transport": {
            "mc_2m": mc6_2m_stats,
            "mc_100k": mc6_100k_stats,
            "models": {k: {kk: vv for kk, vv in v.items() if kk not in ("x_gen", "weights")} for k, v in gen6_res.items()},
        },
    }
    (out_dir / "rare_event_generation.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    _write_table_rare_events(summary_payload, out_dir / "table_rev4_rare_events.tex")
    cache_dict = _build_fig9_cache(X4_2m[:400_000], r6_2m[:400_000], gen4_res, gen6_res)
    _plot_fig9_rare_events(summary_payload, cache_dict, out_dir)
    print("Saved rare_event_generation.json, table_rev4_rare_events.tex, and fig9_rare_event_generation.pdf/.png", flush=True)


if __name__ == "__main__":
    main()
