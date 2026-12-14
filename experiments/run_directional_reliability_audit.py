"""Zero-retraining JCP audits for directional regular variation (Proposition 2),
higher-order/fractional excess-moment scaling, and 4D directional failure-risk estimation.

Outputs:
  - results/revision/directional_reliability_audit.json
  - paper/table_directional_tails.tex (adds exact analytical prefactor E_C & log-corr for 4D/6D OU)
"""

from __future__ import annotations

import copy
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy import special
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_benchmark3_highdim_and_inverse import BASE_M0, TEST_CASES_ND, _make_test_nd_phi  # noqa: E402
from experiments.run_rare_event_generation import _tail_conditioned_flow_sample_and_estimate  # noqa: E402
from experiments.run_revision_multidim import NL_TEST_CASES, _make_nl_phi  # noqa: E402
from src.coupling_flow import (  # noqa: E402
    AlphaConditionedCouplingFlow,
    NDOperatorInputs,
    nd_levy_stable_c,
    simulate_nd_coupled_levy_sde_mc,
)
from src.models_2d import Compactified2DGibbsDeepONet  # noqa: E402


def analytical_ou_directional_prefactor(
    rays_np: np.ndarray,
    a: float,
    c: float,
    alpha: float,
    lam: float,
    t_val: float,
    n_quad: int = 64,
) -> np.ndarray:
    """Exact asymptotic C_true(omega, t) = lim_{r->inf} r^{d+alpha} p_true(r*omega, t)
    for isotropic alpha-stable ring-coupled linear OU via Levy-measure pushforward:
      C_true(omega, t) = lam * C_{d,alpha} * int_0^t exp(-s * tr(A)) ||exp(-s A) omega||_2^{-(d+alpha)} ds.
    """
    d = rays_np.shape[1]
    gl_n, gl_w = np.polynomial.legendre.leggauss(n_quad)
    s_nodes = 0.5 * (gl_n + 1.0) * t_val
    s_wts = 0.5 * t_val * gl_w

    eig_neg = np.array([a + c * (1.0 - math.cos(2.0 * math.pi * m / d)) for m in range(d)], dtype=np.float64)
    tr_neg_A = float(np.sum(eig_neg))
    c_da = float(nd_levy_stable_c(torch.tensor(alpha, dtype=torch.float64), d).item())

    rays_fft2 = np.abs(np.fft.fft(rays_np, axis=1)) ** 2 / float(d)
    exp_part = np.exp(2.0 * s_nodes[:, None, None] * eig_neg[None, None, :])
    norm2 = np.sum(rays_fft2[None, :, :] * exp_part, axis=2)
    integrand = np.exp(s_nodes[:, None] * tr_neg_A) * (norm2 ** (-0.5 * (d + alpha)))
    return lam * c_da * np.sum(s_wts[:, None] * integrand, axis=0)


def _eval_directional_rays_with_prefactor(
    model: torch.nn.Module,
    phi: NDOperatorInputs,
    t_val: float,
    dim: int,
    rays_np: np.ndarray,
    radii_np: np.ndarray,
    ou_case: dict | None = None,
) -> dict:
    mdl64 = copy.deepcopy(model).cpu().to(torch.float64)
    mdl64.eval()
    phi64 = NDOperatorInputs(
        m0=phi.m0.cpu().to(torch.float64),
        s0=phi.s0.cpu().to(torch.float64),
        params=phi.params.cpu().to(torch.float64),
    )
    t_t64 = torch.tensor([[[t_val]]], dtype=torch.float64)
    n_rays = len(rays_np)
    n_r = len(radii_np)
    r_t = torch.tensor(radii_np, dtype=torch.float64).view(1, n_r, 1)
    rays_t = torch.tensor(rays_np, dtype=torch.float64).view(n_rays, 1, dim)
    x_grid = (r_t * rays_t).view(1, 1, n_rays * n_r, dim)
    with torch.no_grad():
        lp = mdl64.log_prob(x_grid, t_t64, phi64).view(n_rays, n_r).numpy()

    log_r = np.log(radii_np)
    betas, log_cs = [], []
    for k in range(n_rays):
        slope, intercept = np.polyfit(log_r, lp[k], 1)
        betas.append(float(-slope))
        log_cs.append(float(intercept))
    betas_arr = np.asarray(betas, dtype=np.float64)
    logc_arr = np.asarray(log_cs, dtype=np.float64)

    res = {
        "n_rays": int(n_rays),
        "r_min": float(radii_np[0]),
        "r_max": float(radii_np[-1]),
        "beta_min": float(np.min(betas_arr)),
        "beta_mean": float(np.mean(betas_arr)),
        "beta_max": float(np.max(betas_arr)),
        "beta_std": float(np.std(betas_arr, ddof=1)),
        "log_prefactor_std": float(np.std(logc_arr, ddof=1)),
        "prefactor_rel_rmse": None,
        "prefactor_log_corr": None,
    }
    if ou_case is not None:
        r_ref = float(radii_np[-1])
        kappa = float(ou_case["alpha"])
        c_hat = np.exp(lp[:, -1]) * (r_ref ** (dim + kappa))
        c_true = analytical_ou_directional_prefactor(
            rays_np,
            a=float(ou_case["a"]),
            c=float(ou_case["c"]),
            alpha=float(ou_case["alpha"]),
            lam=float(ou_case["lam"]),
            t_val=t_val,
        )
        res["prefactor_rel_rmse"] = float(np.sqrt(np.mean(((c_hat - c_true) / c_true) ** 2)))
        res["prefactor_log_corr"] = float(np.corrcoef(np.log(c_hat), np.log(c_true))[0, 1])
        res["c_true_min_max"] = [float(np.min(c_true)), float(np.max(c_true))]
        res["c_hat_min_max"] = [float(np.min(c_hat)), float(np.max(c_hat))]
    return res


def audit_1_directional_prefactors(device: torch.device) -> list[dict]:
    print("=== Audit 1: Directional Exponent & Prefactor Coefficient Recovery ===", flush=True)
    nl_center = (0.15, 0.40, 0.65, 0.175, 1.66, 0.27)
    nl_scale = (0.35, 0.20, 0.20, 0.06, 0.20, 0.12)
    rows = []
    rng_ou = np.random.default_rng(77)
    for d in (4, 6):
        ckpt = ROOT / "results" / "milestone3" / f"b3_{d}d_sp_levy_flow.pt"
        mdl = AlphaConditionedCouplingFlow(
            dim=d, num_params=6, n_layers=4, branch_hidden_dims=[64, 64], coupling_hidden_dims=[64, 64],
            latent_dim=48, drift_degree_gamma=1, t_max=1.5, use_student_t_base=True,
        ).to(device)
        mdl.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        case = TEST_CASES_ND[0]
        phi = _make_test_nd_phi(case, d, device)
        rays = rng_ou.normal(size=(12, d))
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        radii = np.geomspace(20.0, 65.0, 20)
        st = _eval_directional_rays_with_prefactor(mdl, phi, 1.0, d, rays, radii, ou_case=case)
        st.update({"benchmark": "Coupled OU", "dim": d, "true_beta": float(d + case["alpha"])})
        st["max_beta_err"] = float(max(abs(st["beta_min"] - st["true_beta"]), abs(st["beta_max"] - st["true_beta"])))
        rows.append(st)

    # 2D Coupled Duffing
    mdl_2d = Compactified2DGibbsDeepONet(
        num_sensors_per_axis=8, sensor_half_width=3.5, num_params=6,
        branch_hidden_dims=[64, 64], trunk_hidden_dims=[64, 64],
        latent_dim=48, fourier_features=16, ell=2.0, drift_degree_gamma=3,
        t_max=1.5, n_rad=42, n_ang=32,
    ).to(device)
    mdl_2d.load_state_dict(torch.load(ROOT / "results" / "revision" / "b4_2d_sp_levy_deeponet.pt", map_location=device, weights_only=True))
    case_nl = NL_TEST_CASES[0]
    phi_2d = _make_nl_phi(case_nl, 2, device)
    rays_2d = np.random.default_rng(709).normal(size=(16, 2))
    rays_2d /= np.linalg.norm(rays_2d, axis=1, keepdims=True)
    st_2d = _eval_directional_rays_with_prefactor(mdl_2d, phi_2d, 1.5, 2, rays_2d, np.geomspace(6.0, 20.0, 16))
    st_2d.update({"benchmark": "Coupled Duffing", "dim": 2, "true_beta": float(2 + case_nl["alpha"] + 2.0)})
    st_2d["max_beta_err"] = float(max(abs(st_2d["beta_min"] - st_2d["true_beta"]), abs(st_2d["beta_max"] - st_2d["true_beta"])))
    rows.append(st_2d)

    # 4D Coupled Duffing
    mdl_4d = AlphaConditionedCouplingFlow(
        dim=4, num_params=6, n_layers=4, branch_hidden_dims=[64, 64], coupling_hidden_dims=[64, 64],
        latent_dim=48, drift_degree_gamma=3, t_max=1.5, use_student_t_base=True,
        param_center=nl_center, param_scale=nl_scale,
    ).to(device)
    mdl_4d.load_state_dict(torch.load(ROOT / "results" / "revision" / "b5_4d_nl_sp_levy_flow.pt", map_location=device, weights_only=True))
    phi_4d = _make_nl_phi(case_nl, 4, device)
    rays_4d = np.random.default_rng(711).normal(size=(16, 4))
    rays_4d /= np.linalg.norm(rays_4d, axis=1, keepdims=True)
    st_4d = _eval_directional_rays_with_prefactor(mdl_4d, phi_4d, 1.5, 4, rays_4d, np.geomspace(6.5, 18.0, 16))
    st_4d.update({"benchmark": "Coupled Duffing", "dim": 4, "true_beta": float(4 + case_nl["alpha"] + 2.0)})
    st_4d["max_beta_err"] = float(max(abs(st_4d["beta_min"] - st_4d["true_beta"]), abs(st_4d["beta_max"] - st_4d["true_beta"])))
    rows.append(st_4d)

    for r in rows:
        ec_s = f"{r['prefactor_rel_rmse']:.3f}" if r["prefactor_rel_rmse"] is not None else "--"
        cr_s = f"{r['prefactor_log_corr']:.3f}" if r["prefactor_log_corr"] is not None else "--"
        print(
            f"  {r['benchmark']:15s} {r['dim']}D: max_err={r['max_beta_err']:.3f}, sd(logC)={r['log_prefactor_std']:.3f}, "
            f"E_C={ec_s}, Corr={cr_s}",
            flush=True,
        )

    tex_lines = [
        r"\begin{table}[width=\linewidth,pos=!htbp]",
        r"\centering",
        r"\caption{Ray-wise directional tail exponents, prefactor spread, and exact L\'evy-pushforward coefficient recovery across multi-dimensional benchmarks.}",
        r"\label{tab:directional_tails}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r"\relax Benchmark & Dim. & True $d{+}\kappa$ & Min $\hat{\beta}_k$ & Mean $\hat{\beta}_k$ & Max $\hat{\beta}_k$ & $\max_k |\hat{\beta}_k - (d{+}\kappa)|$ & $\mathrm{SD}_k(\log\hat{C}_k)$ & $E_C \downarrow$ & $\mathrm{Corr}(\log C) \uparrow$ \\",
        r"\midrule",
    ]
    for r in rows:
        ec_s = f"{r['prefactor_rel_rmse']:.3f}" if r["prefactor_rel_rmse"] is not None else "--"
        cr_s = f"{r['prefactor_log_corr']:.3f}" if r["prefactor_log_corr"] is not None else "--"
        tex_lines.append(
            f"\\relax {r['benchmark']} & {r['dim']}D & {r['true_beta']:.2f} & "
            f"{r['beta_min']:.3f} & {r['beta_mean']:.3f} & {r['beta_max']:.3f} & "
            f"{r['max_beta_err']:.3f} & {r['log_prefactor_std']:.3f} & {ec_s} & {cr_s} \\\\"
        )
    tex_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{adjustbox}",
        r"\end{table}",
        "",
    ]
    (ROOT / "paper" / "table_directional_tails.tex").write_text("\n".join(tex_lines), encoding="utf-8")
    return rows


def audit_2_higher_moments(device: torch.device) -> dict:
    print("\n=== Audit 2: Higher-Order and Fractional Conditional Excess Moments ===", flush=True)
    nl_center = (0.15, 0.40, 0.65, 0.175, 1.66, 0.27)
    nl_scale = (0.35, 0.20, 0.20, 0.06, 0.20, 0.12)

    def _moment_ratio_coef(kappa: float, q: float) -> float:
        return (math.gamma(q + 1.0) * math.gamma(kappa - q) / math.gamma(kappa)) ** (1.0 / q)

    # 4D Coupled Duffing (kappa = 3.5 > 2): q = 1, 2
    mdl_tc = AlphaConditionedCouplingFlow(
        dim=4, num_params=6, n_layers=4, branch_hidden_dims=[64, 64], coupling_hidden_dims=[64, 64],
        latent_dim=48, drift_degree_gamma=3, t_max=1.5, use_student_t_base=True,
        param_center=nl_center, param_scale=nl_scale,
    ).to(device)
    mdl_tc.load_state_dict(torch.load(ROOT / "results" / "revision" / "b5_4d_nl_sp_levy_flow_tailcal.pt", map_location=device, weights_only=True))
    mdl_tc.eval()
    phi_4d = _make_nl_phi(NL_TEST_CASES[0], 4, device)
    kappa_4d = 3.5
    thrs_4d = [5.50, 8.50, 13.00]
    duff_reps = {str(r): {"q1": [], "q2": [], "sd": []} for r in thrs_4d}
    for rep in range(30):
        res_r = _tail_conditioned_flow_sample_and_estimate(mdl_tc, phi_4d, 1.0, thrs_4d, n_gen=16384, eta_def=0.05, seed=2027 + rep)
        rad = np.linalg.norm(res_r["x_gen"], axis=1)
        w = res_r["weights"]
        for r in thrs_4d:
            mask = rad >= r
            exc = rad[mask] - r
            wm = w[mask]
            wsum = np.sum(wm)
            m1 = float(np.sum(wm * exc) / wsum)
            m2 = float(np.sum(wm * (exc ** 2)) / wsum)
            sd = float(math.sqrt(max(m2 - m1 * m1, 0.0)))
            duff_reps[str(r)]["q1"].append(m1)
            duff_reps[str(r)]["q2"].append(m2)
            duff_reps[str(r)]["sd"].append(sd)

    c1_4d = _moment_ratio_coef(kappa_4d, 1.0)
    c2_4d = _moment_ratio_coef(kappa_4d, 2.0)
    csd_4d = math.sqrt(kappa_4d) / ((kappa_4d - 1.0) * math.sqrt(kappa_4d - 2.0))
    out_4d = {}
    for r in thrs_4d:
        m1_arr = np.array(duff_reps[str(r)]["q1"])
        m2_arr = np.array(duff_reps[str(r)]["q2"])
        sd_arr = np.array(duff_reps[str(r)]["sd"])
        rms_arr = np.sqrt(m2_arr)
        out_4d[f"{r:.2f}"] = {
            "m1_mean": float(np.mean(m1_arr)),
            "m1_theory": c1_4d * r,
            "chi1": float(np.mean(m1_arr) / (c1_4d * r)),
            "m2_mean": float(np.mean(m2_arr)),
            "m2_theory": (c2_4d * r) ** 2,
            "rms_mean": float(np.mean(rms_arr)),
            "chi2": float(np.mean(rms_arr) / (c2_4d * r)),
            "sd_mean": float(np.mean(sd_arr)),
            "sd_theory": csd_4d * r,
            "sd_ratio": float(np.mean(sd_arr) / (csd_4d * r)),
        }
        st = out_4d[f"{r:.2f}"]
        print(
            f"  [4D Duffing r={r:.2f}] q=1: {st['m1_mean']:.3f} vs {st['m1_theory']:.3f} (chi1={st['chi1']:.3f}) | "
            f"q=2 sqrt: {st['rms_mean']:.3f} vs {c2_4d*r:.3f} (chi2={st['chi2']:.3f}) | SD={st['sd_mean']:.3f} vs {st['sd_theory']:.3f}",
            flush=True,
        )

    # 6D Coupled OU (kappa = 1.55 < 2): q = 1.0, q = 1.25 < kappa
    mdl6 = AlphaConditionedCouplingFlow(
        dim=6, num_params=6, n_layers=4, branch_hidden_dims=[64, 64], coupling_hidden_dims=[64, 64],
        latent_dim=48, drift_degree_gamma=1, t_max=1.5, use_student_t_base=True,
    ).to(device)
    mdl6.load_state_dict(torch.load(ROOT / "results" / "milestone3" / "b3_6d_sp_levy_flow.pt", map_location=device, weights_only=True))
    mdl6.eval()
    phi6 = _make_test_nd_phi(TEST_CASES_ND[0], 6, device)
    kappa_6d = float(TEST_CASES_ND[0]["alpha"])
    thrs_6d = [8.00, 75.00]
    ou6_reps = {str(r): {"q1": [], "q125": []} for r in thrs_6d}
    for rep in range(30):
        res_r = _tail_conditioned_flow_sample_and_estimate(mdl6, phi6, 1.0, thrs_6d, n_gen=16384, eta_def=0.05, seed=3001 + rep)
        rad = np.linalg.norm(res_r["x_gen"], axis=1)
        w = res_r["weights"]
        for r in thrs_6d:
            mask = rad >= r
            exc = rad[mask] - r
            wm = w[mask]
            wsum = np.sum(wm)
            ou6_reps[str(r)]["q1"].append(float(np.sum(wm * exc) / wsum))
            ou6_reps[str(r)]["q125"].append(float(np.sum(wm * (exc ** 1.25)) / wsum))

    c1_6d = _moment_ratio_coef(kappa_6d, 1.0)
    c125_6d = _moment_ratio_coef(kappa_6d, 1.25)
    out_6d = {}
    for r in thrs_6d:
        m1_arr = np.array(ou6_reps[str(r)]["q1"])
        q125_root = np.array(ou6_reps[str(r)]["q125"]) ** (1.0 / 1.25)
        out_6d[f"{r:.2f}"] = {
            "m1_mean": float(np.mean(m1_arr)),
            "m1_theory": c1_6d * r,
            "chi1": float(np.mean(m1_arr) / (c1_6d * r)),
            "q125_root_mean": float(np.mean(q125_root)),
            "q125_root_median": float(np.median(q125_root)),
            "q125_root_theory": c125_6d * r,
            "chi_1p25_mean": float(np.mean(q125_root) / (c125_6d * r)),
            "chi_1p25_median": float(np.median(q125_root) / (c125_6d * r)),
        }
        st = out_6d[f"{r:.2f}"]
        print(
            f"  [6D OU r={r:.2f}] q=1: {st['m1_mean']:.2f} vs {st['m1_theory']:.2f} (chi1={st['chi1']:.3f}) | "
            f"q=1.25 root: mean={st['q125_root_mean']:.2f}, med={st['q125_root_median']:.2f} vs {st['q125_root_theory']:.2f} (chi_1.25={st['chi_1p25_mean']:.3f})",
            flush=True,
        )
    return {"4d_duffing": out_4d, "6d_ou": out_6d}


def _mc_4d_ou_worker(args: tuple) -> np.ndarray:
    case, t_eval, n_paths, dt, seed = args
    m0 = case["m0_scale"] * BASE_M0[:4]
    s0 = np.full(4, float(case["s0"]), dtype=np.float64)
    return simulate_nd_coupled_levy_sde_mc(
        d=4, t=t_eval, m0=m0, s0=s0, a=case["a"], c_couple=case["c"], b_nl=0.0,
        D=case["D"], alpha=case["alpha"], lambda_jump=case["lam"],
        n_paths=n_paths, dt=dt, seed=seed,
    ).astype(np.float32)


def audit_3_directional_reliability_4d_ou(device: torch.device) -> dict:
    print("\n=== Audit 3: 4D Coupled OU Directional Failure-Risk Estimation ===", flush=True)
    d = 4
    case = TEST_CASES_ND[0]
    t_eval = 1.0
    mdl4 = AlphaConditionedCouplingFlow(
        dim=d, num_params=6, n_layers=4, branch_hidden_dims=[64, 64], coupling_hidden_dims=[64, 64],
        latent_dim=48, drift_degree_gamma=1, t_max=1.5, use_student_t_base=True,
    ).to(device)
    mdl4.load_state_dict(torch.load(ROOT / "results" / "milestone3" / "b3_4d_sp_levy_flow.pt", map_location=device, weights_only=True))
    mdl4.eval()
    phi4 = _make_test_nd_phi(case, d, device)

    u_sync = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    u_alt = np.array([0.5, -0.5, 0.5, -0.5], dtype=np.float64)
    cos2_thr = 0.5

    # Exact Corollary 2 angular share via 262,144 Quasi-MC/random uniform draws on S^3
    rng_s = np.random.default_rng(12345)
    sph = rng_s.normal(size=(262144, d))
    sph /= np.linalg.norm(sph, axis=1, keepdims=True)
    c_sph = analytical_ou_directional_prefactor(
        sph, a=case["a"], c=case["c"], alpha=case["alpha"], lam=case["lam"], t_val=t_eval, n_quad=32
    )
    m_sync_s = (sph @ u_sync) ** 2 >= cos2_thr
    m_alt_s = (~m_sync_s) & (((sph @ u_alt) ** 2 >= cos2_thr))
    c_tot = float(np.sum(c_sph))
    cor2_sync_share = float(np.sum(c_sph[m_sync_s]) / c_tot)
    cor2_alt_share = float(np.sum(c_sph[m_alt_s]) / c_tot)
    cor2_rest_share = 1.0 - cor2_sync_share - cor2_alt_share
    # Theoretical isotropic solid-angle fraction of a cone |<w, u>|^2 >= 0.5 on S^3 is 0.5 - 1/pi
    iso_cone_share = 0.5 - 1.0 / math.pi
    print(
        f"  Exact Corollary 2 shares (isotropic cone={iso_cone_share:.4f}): "
        f"sync={cor2_sync_share:.4f}, alt={cor2_alt_share:.4f}, mid={cor2_rest_share:.4f} "
        f"(ratio sync/alt={cor2_sync_share/cor2_alt_share:.2f}x)",
        flush=True,
    )

    # 30-rep SP-Levy-Flow-IS directional risk at r in {10.0, 25.0}
    thrs = [10.0, 25.0]
    is_stats = {f"{r:.1f}": {sec: {"p": [], "share": [], "ex": []} for sec in ("all", "sync", "alt")} for r in thrs}
    for rep in range(30):
        res_r = _tail_conditioned_flow_sample_and_estimate(mdl4, phi4, t_eval, thrs, n_gen=16384, eta_def=0.05, seed=4001 + rep)
        xg = res_r["x_gen"].astype(np.float64)
        w = res_r["weights"].astype(np.float64)
        rad = np.linalg.norm(xg, axis=1)
        dirs = xg / np.maximum(rad[:, None], 1e-12)
        in_sync = (dirs @ u_sync) ** 2 >= cos2_thr
        in_alt = (~in_sync) & (((dirs @ u_alt) ** 2 >= cos2_thr))
        for r in thrs:
            k = f"{r:.1f}"
            m_all = rad >= r
            p_all = float(np.sum(w * m_all) / len(w))
            is_stats[k]["all"]["p"].append(p_all)
            is_stats[k]["all"]["share"].append(1.0)
            is_stats[k]["all"]["ex"].append(float(np.sum(w[m_all] * (rad[m_all] - r)) / np.sum(w[m_all])))
            for sec, smask in (("sync", in_sync), ("alt", in_alt)):
                ms = m_all & smask
                ps = float(np.sum(w * ms) / len(w))
                is_stats[k][sec]["p"].append(ps)
                is_stats[k][sec]["share"].append(ps / max(p_all, 1e-30))
                is_stats[k][sec]["ex"].append(float(np.sum(w[ms] * (rad[ms] - r)) / np.sum(w[ms])) if np.any(ms) else float("nan"))

    # Independent 2M-path Kanter MC validation (8 parallel workers, dt=0.005)
    t0_mc = time.perf_counter()
    n_mc = 2_000_000
    n_w = 8
    per_w = n_mc // n_w
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        mc_chunks = list(ex.map(_mc_4d_ou_worker, [(case, t_eval, per_w, 0.005, 8100 + i) for i in range(n_w)]))
    x_mc = np.concatenate(mc_chunks, axis=0).astype(np.float64)
    mc_wall_s = time.perf_counter() - t0_mc
    rad_mc = np.linalg.norm(x_mc, axis=1)
    dirs_mc = x_mc / np.maximum(rad_mc[:, None], 1e-12)
    mc_sync = (dirs_mc @ u_sync) ** 2 >= cos2_thr
    mc_alt = (~mc_sync) & (((dirs_mc @ u_alt) ** 2 >= cos2_thr))

    mc_stats = {}
    is_summary = {}
    for r in thrs:
        k = f"{r:.1f}"
        m_all = rad_mc >= r
        cnt_all = int(np.sum(m_all))
        p_all = cnt_all / n_mc
        mc_stats[k] = {
            "all": {
                "count": cnt_all,
                "p": float(p_all),
                "p_se": float(math.sqrt(p_all * (1.0 - p_all) / n_mc)),
                "share": 1.0,
                "ex": float(np.mean(rad_mc[m_all] - r)),
                "ex_se": float(np.std(rad_mc[m_all] - r, ddof=1) / math.sqrt(max(cnt_all, 2))),
            }
        }
        for sec, smask in (("sync", mc_sync), ("alt", mc_alt)):
            ms = m_all & smask
            cnt_s = int(np.sum(ms))
            ps = cnt_s / n_mc
            sh = cnt_s / max(cnt_all, 1)
            mc_stats[k][sec] = {
                "count": cnt_s,
                "p": float(ps),
                "p_se": float(math.sqrt(ps * (1.0 - ps) / n_mc)),
                "share": float(sh),
                "share_se": float(math.sqrt(sh * (1.0 - sh) / max(cnt_all, 1))),
                "ex": float(np.mean(rad_mc[ms] - r)) if cnt_s > 0 else float("nan"),
                "ex_se": float(np.std(rad_mc[ms] - r, ddof=1) / math.sqrt(max(cnt_s, 2))) if cnt_s > 1 else float("nan"),
            }

        is_summary[k] = {}
        for sec in ("all", "sync", "alt"):
            p_arr = np.array(is_stats[k][sec]["p"])
            sh_arr = np.array(is_stats[k][sec]["share"])
            ex_arr = np.array(is_stats[k][sec]["ex"])
            is_summary[k][sec] = {
                "p_mean": float(np.mean(p_arr)),
                "p_ci95": float(1.96 * np.std(p_arr, ddof=1) / math.sqrt(30)),
                "share_mean": float(np.mean(sh_arr)),
                "share_ci95": float(1.96 * np.std(sh_arr, ddof=1) / math.sqrt(30)),
                "ex_mean": float(np.nanmean(ex_arr)),
                "ex_ci95": float(1.96 * np.nanstd(ex_arr, ddof=1) / math.sqrt(30)),
            }

        print(f"  [r >= {k} | MC {mc_wall_s:.1f}s]", flush=True)
        for sec in ("all", "sync", "alt"):
            ms_s = mc_stats[k][sec]
            is_s = is_summary[k][sec]
            print(
                f"    {sec:4s}: P_IS={is_s['p_mean']:.3e}+/-{is_s['p_ci95']:.2e} vs MC={ms_s['p']:.3e}+/-{ms_s['p_se']*1.96:.2e} (hits={ms_s['count']}) | "
                f"Share: IS={is_s['share_mean']:.4f} vs MC={ms_s['share']:.4f} | Ex: IS={is_s['ex_mean']:.2f} vs MC={ms_s['ex']:.2f}",
                flush=True,
            )

    return {
        "corollary2_exact_shares": {
            "isotropic_cone_share": iso_cone_share,
            "sync_share": cor2_sync_share,
            "alt_share": cor2_alt_share,
            "mid_share": cor2_rest_share,
            "sync_over_alt_ratio": cor2_sync_share / cor2_alt_share,
        },
        "mc_wall_s": mc_wall_s,
        "is_summary": is_summary,
        "mc_stats": mc_stats,
    }


def main() -> None:
    device = torch.device("cpu")
    a1 = audit_1_directional_prefactors(device)
    a2 = audit_2_higher_moments(device)
    a3 = audit_3_directional_reliability_4d_ou(device)
    out = {
        "audit1_directional_prefactors": a1,
        "audit2_higher_moments": a2,
        "audit3_4d_ou_directional_risk": a3,
    }
    out_path = ROOT / "results" / "revision" / "directional_reliability_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} and paper/table_directional_tails.tex", flush=True)


if __name__ == "__main__":
    main()
