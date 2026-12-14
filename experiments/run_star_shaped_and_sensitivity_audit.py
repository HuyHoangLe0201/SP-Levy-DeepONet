"""Zero-retraining JCP audits for Corollary 3 (anisotropic quadratic limit-state reliability)
and differentiable score-derivative risk sensitivity on 4D coupled OU.

Outputs:
  - results/revision/star_shaped_sensitivity_audit.json
  - paper/table_quadratic_risk.tex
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_benchmark3_highdim_and_inverse import BASE_M0, TEST_CASES_ND, _make_test_nd_phi  # noqa: E402
from experiments.run_directional_reliability_audit import (  # noqa: E402
    _mc_4d_ou_worker,
    analytical_ou_directional_prefactor,
)
from experiments.run_rare_event_generation import _tail_conditioned_flow_sample_and_estimate  # noqa: E402
from src.coupling_flow import AlphaConditionedCouplingFlow, NDOperatorInputs  # noqa: E402


def _build_4d_circulant_quadratic_matrices() -> tuple[np.ndarray, np.ndarray]:
    """Build unit-determinant (det Q = 1) SPD limit-state matrices in the 4D ring-circulant eigenbasis."""
    u0 = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    u1 = np.array([1.0, 0.0, -1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)
    u2 = np.array([0.5, -0.5, 0.5, -0.5], dtype=np.float64)
    u3 = np.array([0.0, 1.0, 0.0, -1.0], dtype=np.float64) / math.sqrt(2.0)
    U = np.column_stack([u0, u1, u2, u3])
    Q_sync = U @ np.diag([2.0, 1.0, 0.5, 1.0]) @ U.T
    Q_alt = U @ np.diag([0.5, 1.0, 2.0, 1.0]) @ U.T
    return Q_sync, Q_alt


def _cor3_quadratic_prob(
    sph: np.ndarray,
    c_sph: np.ndarray,
    Q: np.ndarray,
    u_thr: float,
    kappa: float,
) -> float:
    """Corollary 3 asymptotic failure probability P(sqrt(x^T Q x) >= u)."""
    s3_area = 2.0 * (math.pi ** 2)
    q_quad = np.einsum("ni,ij,nj->n", sph, Q, sph)
    ang_int = s3_area * float(np.mean(c_sph * (q_quad ** (0.5 * kappa))))
    return float((u_thr ** (-kappa)) / kappa * ang_int)


def audit_a_quadratic_reliability_4d_ou(
    mdl4: AlphaConditionedCouplingFlow,
    phi4: NDOperatorInputs,
    case: dict,
    t_eval: float,
) -> dict:
    print("=== Part A: Corollary 3 Anisotropic Quadratic Limit-State Reliability (4D OU) ===", flush=True)
    d = 4
    kappa = float(case["alpha"])
    Q_sync, Q_alt = _build_4d_circulant_quadratic_matrices()
    Q_map = {"Q_sync": Q_sync, "Q_alt": Q_alt}
    us = [10.0, 25.0]

    # Exact Corollary 3 spherical integral on S^3 (262,144 uniform directions)
    rng_s = np.random.default_rng(12345)
    sph = rng_s.normal(size=(262144, d))
    sph /= np.linalg.norm(sph, axis=1, keepdims=True)
    c_sph = analytical_ou_directional_prefactor(
        sph, a=case["a"], c=case["c"], alpha=kappa, lam=case["lam"], t_val=t_eval, n_quad=32
    )
    cor3 = {}
    for u in us:
        uk = f"{u:.1f}"
        p_s = _cor3_quadratic_prob(sph, c_sph, Q_sync, u, kappa)
        p_a = _cor3_quadratic_prob(sph, c_sph, Q_alt, u, kappa)
        cor3[uk] = {
            "Q_sync_p": p_s,
            "Q_alt_p": p_a,
            "sync_over_alt": p_s / p_a,
            "ex_ckm": u / (kappa - 1.0),
        }
        print(
            f"  [Cor.3 u={uk}] P(Q_sync)={p_s:.3e}, P(Q_alt)={p_a:.3e}, ratio={p_s/p_a:.2f}x, Ex_CKM={u/(kappa-1):.2f}",
            flush=True,
        )

    # Zero-retraining SP-Levy-Flow-IS (30 replications, N_gen=16,384)
    # Minimal norm inside {g_Q(x) >= u} is u / sqrt(lambda_max(Q)) = u / sqrt(2)
    is_raw = {f"{u:.1f}": {qk: {"p": [], "ex": []} for qk in Q_map} for u in us}
    is_ratios = {f"{u:.1f}": [] for u in us}
    t_is0 = time.perf_counter()
    for rep in range(30):
        res_r = _tail_conditioned_flow_sample_and_estimate(
            mdl4, phi4, t_eval, [u / math.sqrt(2.0) for u in us], n_gen=16384, eta_def=0.05, seed=5001 + rep
        )
        xg = res_r["x_gen"].astype(np.float64)
        w = res_r["weights"].astype(np.float64)
        g_vals = {
            qk: np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", xg, Qm, xg), 0.0))
            for qk, Qm in Q_map.items()
        }
        for u in us:
            uk = f"{u:.1f}"
            ps = {}
            for qk, gv in g_vals.items():
                m = gv >= u
                p_est = float(np.sum(w * m) / len(w))
                ex_est = float(np.sum(w[m] * (gv[m] - u)) / np.sum(w[m])) if np.any(m) else float("nan")
                is_raw[uk][qk]["p"].append(p_est)
                is_raw[uk][qk]["ex"].append(ex_est)
                ps[qk] = p_est
            is_ratios[uk].append(ps["Q_sync"] / max(ps["Q_alt"], 1e-30))
    is_wall_s = time.perf_counter() - t_is0

    is_summary = {}
    for u in us:
        uk = f"{u:.1f}"
        is_summary[uk] = {}
        for qk in Q_map:
            p_arr = np.asarray(is_raw[uk][qk]["p"], dtype=np.float64)
            ex_arr = np.asarray(is_raw[uk][qk]["ex"], dtype=np.float64)
            is_summary[uk][qk] = {
                "p_mean": float(np.mean(p_arr)),
                "p_ci95": float(1.96 * np.std(p_arr, ddof=1) / math.sqrt(30)),
                "ex_mean": float(np.nanmean(ex_arr)),
                "ex_ci95": float(1.96 * np.nanstd(ex_arr, ddof=1) / math.sqrt(30)),
            }
        r_arr = np.asarray(is_ratios[uk], dtype=np.float64)
        is_summary[uk]["sync_over_alt_mean"] = float(np.mean(r_arr))
        is_summary[uk]["sync_over_alt_ci95"] = float(1.96 * np.std(r_arr, ddof=1) / math.sqrt(30))

    # Independent 2M-path Kanter MC (8 workers, dt=0.005)
    t_mc0 = time.perf_counter()
    n_mc = 2_000_000
    n_w = 8
    per_w = n_mc // n_w
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        mc_chunks = list(ex.map(_mc_4d_ou_worker, [(case, t_eval, per_w, 0.005, 9100 + i) for i in range(n_w)]))
    x_mc = np.concatenate(mc_chunks, axis=0).astype(np.float64)
    mc_wall_s = time.perf_counter() - t_mc0

    g_mc = {
        qk: np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", x_mc, Qm, x_mc), 0.0))
        for qk, Qm in Q_map.items()
    }
    mc_summary = {}
    for u in us:
        uk = f"{u:.1f}"
        mc_summary[uk] = {}
        for qk, gv in g_mc.items():
            m = gv >= u
            cnt = int(np.sum(m))
            p_mc = cnt / n_mc
            mc_summary[uk][qk] = {
                "count": cnt,
                "p": float(p_mc),
                "p_ci95": float(1.96 * math.sqrt(p_mc * (1.0 - p_mc) / n_mc)),
                "ex": float(np.mean(gv[m] - u)) if cnt > 0 else float("nan"),
                "ex_ci95": float(1.96 * np.std(gv[m] - u, ddof=1) / math.sqrt(max(cnt, 2))) if cnt > 1 else float("nan"),
            }
        mc_summary[uk]["sync_over_alt"] = mc_summary[uk]["Q_sync"]["p"] / mc_summary[uk]["Q_alt"]["p"]
        print(
            f"  [u >= {uk} | IS={is_wall_s:.2f}s MC={mc_wall_s:.1f}s]\n"
            f"    Q_sync: P_IS={is_summary[uk]['Q_sync']['p_mean']:.3e}+/-{is_summary[uk]['Q_sync']['p_ci95']:.2e}, "
            f"MC={mc_summary[uk]['Q_sync']['p']:.3e}+/-{mc_summary[uk]['Q_sync']['p_ci95']:.2e} (hits={mc_summary[uk]['Q_sync']['count']}) | "
            f"Ex: IS={is_summary[uk]['Q_sync']['ex_mean']:.2f} vs MC={mc_summary[uk]['Q_sync']['ex']:.2f}\n"
            f"    Q_alt : P_IS={is_summary[uk]['Q_alt']['p_mean']:.3e}+/-{is_summary[uk]['Q_alt']['p_ci95']:.2e}, "
            f"MC={mc_summary[uk]['Q_alt']['p']:.3e}+/-{mc_summary[uk]['Q_alt']['p_ci95']:.2e} (hits={mc_summary[uk]['Q_alt']['count']}) | "
            f"Ex: IS={is_summary[uk]['Q_alt']['ex_mean']:.2f} vs MC={mc_summary[uk]['Q_alt']['ex']:.2f} | "
            f"ratio IS={is_summary[uk]['sync_over_alt_mean']:.2f}x vs MC={mc_summary[uk]['sync_over_alt']:.2f}x",
            flush=True,
        )

    # Write clean table paper/table_quadratic_risk.tex
    lines = [
        r"\begin{table}[width=\linewidth,pos=!htbp]",
        r"\centering",
        r"\caption{Zero-retraining 4D coupled OU quadratic limit-state reliability ($t = 1.0$) against Kanter MC and Corollary~\ref{cor:star_shaped_reliability}.}",
        r"\label{tab:quadratic_risk}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"\relax Threshold & Limit-State & $P_{\mathrm{Cor3}}$ & $\hat{P}_{\mathrm{IS}}$ & $\hat{P}_{\mathrm{MC}}$ & Ratio ($\mathrm{IS} / \mathrm{MC} / \mathrm{Cor3}$) & $\widehat{\mathrm{Ex}}_{\mathrm{IS}}$ & $\widehat{\mathrm{Ex}}_{\mathrm{MC}}$ & CKM $u/(\kappa{-}1)$ \\",
        r"\midrule",
    ]
    for idx_u, u in enumerate(us):
        uk = f"{u:.1f}"
        c3 = cor3[uk]
        iss = is_summary[uk]
        mcs = mc_summary[uk]
        ratio_str = f"{iss['sync_over_alt_mean']:.2f} / {mcs['sync_over_alt']:.2f} / {c3['sync_over_alt']:.2f}"
        lines.append(
            f"\\relax $u \\ge {uk}$ & $g_{{Q_{{\\mathrm{{sync}}}}}}(x)$ & {c3['Q_sync_p']:.2e} & "
            f"{iss['Q_sync']['p_mean']:.2e} & {mcs['Q_sync']['p']:.2e} & \\multirow{{2}}{{*}}{{{ratio_str}}} & "
            f"{iss['Q_sync']['ex_mean']:.2f} & {mcs['Q_sync']['ex']:.2f} & {c3['ex_ckm']:.2f} \\\\"
        )
        lines.append(
            f"\\relax  & $g_{{Q_{{\\mathrm{{alt}}}}}}(x)$ & {c3['Q_alt_p']:.2e} & "
            f"{iss['Q_alt']['p_mean']:.2e} & {mcs['Q_alt']['p']:.2e} &  & "
            f"{iss['Q_alt']['ex_mean']:.2f} & {mcs['Q_alt']['ex']:.2f} & {c3['ex_ckm']:.2f} \\\\"
        )
        if idx_u == 0:
            lines.append(r"\midrule")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{adjustbox}",
        r"\end{table}",
        "",
    ]
    (ROOT / "paper" / "table_quadratic_risk.tex").write_text("\n".join(lines), encoding="utf-8")

    return {
        "corollary3": cor3,
        "is_wall_s": is_wall_s,
        "mc_wall_s": mc_wall_s,
        "is_summary": is_summary,
        "mc_summary": mc_summary,
    }


def audit_b_score_sensitivity_4d_ou(
    mdl4: AlphaConditionedCouplingFlow,
    phi4: NDOperatorInputs,
    case: dict,
    t_eval: float,
) -> dict:
    print("\n=== Part B: Score-Derivative Log-Risk Sensitivity (4D OU, u=10.0) ===", flush=True)
    d = 4
    Q_sync, Q_alt = _build_4d_circulant_quadratic_matrices()
    mdl64 = copy.deepcopy(mdl4).cpu().to(torch.float64)
    mdl64.eval()
    t_t64 = torch.tensor([[[t_eval]]], dtype=torch.float64)
    m0_64 = phi4.m0.cpu().to(torch.float64)
    s0_64 = phi4.s0.cpu().to(torch.float64)
    p0_64 = phi4.params.cpu().to(torch.float64)

    # Exact Corollary 3 analytical sensitivities wrt (a=0, c=1, alpha=4)
    rng_s = np.random.default_rng(12345)
    sph = rng_s.normal(size=(262144, d))
    sph /= np.linalg.norm(sph, axis=1, keepdims=True)
    q_s = np.einsum("ni,ij,nj->n", sph, Q_sync, sph)
    q_a = np.einsum("ni,ij,nj->n", sph, Q_alt, sph)

    def _cor3_log_probs(a_v: float, c_v: float, al_v: float) -> dict[str, float]:
        c_sp = analytical_ou_directional_prefactor(sph, a=a_v, c=c_v, alpha=al_v, lam=case["lam"], t_val=t_eval, n_quad=48)
        s3 = 2.0 * (math.pi ** 2)
        u = 10.0
        p_ball = math.log((u ** (-al_v)) / al_v * s3 * float(np.mean(c_sp)))
        p_qs = math.log((u ** (-al_v)) / al_v * s3 * float(np.mean(c_sp * (q_s ** (0.5 * al_v)))))
        p_qa = math.log((u ** (-al_v)) / al_v * s3 * float(np.mean(c_sp * (q_a ** (0.5 * al_v)))))
        return {"ball_r10": p_ball, "Q_sync_u10": p_qs, "Q_alt_u10": p_qa}

    h_ref = 1e-4
    param_specs = [("a", 0), ("c", 1), ("alpha", 4)]
    cor3_sens = {ev: {} for ev in ("ball_r10", "Q_sync_u10", "Q_alt_u10")}
    for pname, _ in param_specs:
        da = h_ref if pname == "a" else 0.0
        dc = h_ref if pname == "c" else 0.0
        dl = h_ref if pname == "alpha" else 0.0
        lp_p = _cor3_log_probs(case["a"] + da, case["c"] + dc, case["alpha"] + dl)
        lp_m = _cor3_log_probs(case["a"] - da, case["c"] - dc, case["alpha"] - dl)
        for ev in cor3_sens:
            cor3_sens[ev][pname] = (lp_p[ev] - lp_m[ev]) / (2.0 * h_ref)

    # 30-rep autodiff score sensitivity + CRN finite-difference check
    events = ("ball_r10", "Q_sync_u10", "Q_alt_u10")
    score_reps = {ev: {p: [] for p, _ in param_specs} for ev in events}
    crn_fd_reps = {ev: {p: [] for p, _ in param_specs} for ev in events}
    h_fd = 1e-3

    t_sens0 = time.perf_counter()
    for rep in range(30):
        res_r = _tail_conditioned_flow_sample_and_estimate(
            mdl4, phi4, t_eval, [10.0 / math.sqrt(2.0)], n_gen=16384, eta_def=0.05, seed=6001 + rep
        )
        xg = res_r["x_gen"].astype(np.float64)
        w0 = res_r["weights"].astype(np.float64)
        rad = np.linalg.norm(xg, axis=1)
        gs = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", xg, Q_sync, xg), 0.0))
        ga = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", xg, Q_alt, xg), 0.0))
        masks = {
            "ball_r10": rad >= 10.0,
            "Q_sync_u10": gs >= 10.0,
            "Q_alt_u10": ga >= 10.0,
        }

        x_t64 = torch.tensor(xg, dtype=torch.float64).view(1, 1, len(xg), d)
        # Autodiff score derivative via linear reweighted objective per event
        p_req = p0_64.clone().detach().requires_grad_(True)
        phi_req = NDOperatorInputs(m0=m0_64, s0=s0_64, params=p_req)
        lp_base = mdl64.log_prob(x_t64, t_t64, phi_req).squeeze()
        lp0_np = lp_base.detach().numpy()

        for ev, m in masks.items():
            wm = w0 * m.astype(np.float64)
            wt_t = torch.tensor(wm / np.sum(wm), dtype=torch.float64)
            obj = torch.sum(wt_t * lp_base)
            grad_p = torch.autograd.grad(obj, p_req, retain_graph=True)[0].detach().numpy().ravel()
            for pname, idx_p in param_specs:
                score_reps[ev][pname].append(float(grad_p[idx_p]))

        # CRN central finite difference on importance-reweighted log P(A)
        with torch.no_grad():
            for pname, idx_p in param_specs:
                dp = torch.zeros_like(p0_64)
                dp[0, idx_p] = h_fd
                lp_plus = mdl64.log_prob(x_t64, t_t64, NDOperatorInputs(m0=m0_64, s0=s0_64, params=p0_64 + dp)).squeeze().numpy()
                lp_minus = mdl64.log_prob(x_t64, t_t64, NDOperatorInputs(m0=m0_64, s0=s0_64, params=p0_64 - dp)).squeeze().numpy()
                w_plus = w0 * np.exp(np.clip(lp_plus - lp0_np, -40.0, 40.0))
                w_minus = w0 * np.exp(np.clip(lp_minus - lp0_np, -40.0, 40.0))
                for ev, m in masks.items():
                    logp_plus = math.log(max(float(np.mean(w_plus[m])) if np.any(m) else 1e-30, 1e-30))
                    # Mean over all samples with mask
                    p_pl = max(float(np.sum(w_plus * m) / len(w0)), 1e-30)
                    p_mn = max(float(np.sum(w_minus * m) / len(w0)), 1e-30)
                    crn_fd_reps[ev][pname].append((math.log(p_pl) - math.log(p_mn)) / (2.0 * h_fd))
    sens_wall_s = time.perf_counter() - t_sens0

    summary = {"cor3_exact": cor3_sens, "operator_score": {}, "wall_s": sens_wall_s}
    max_ad_fd_diff = 0.0
    for ev in events:
        summary["operator_score"][ev] = {}
        print(f"  [Event: {ev}]", flush=True)
        for pname, _ in param_specs:
            s_arr = np.asarray(score_reps[ev][pname], dtype=np.float64)
            f_arr = np.asarray(crn_fd_reps[ev][pname], dtype=np.float64)
            ad_fd = float(np.max(np.abs(s_arr - f_arr)))
            max_ad_fd_diff = max(max_ad_fd_diff, ad_fd)
            summary["operator_score"][ev][pname] = {
                "score_mean": float(np.mean(s_arr)),
                "score_ci95": float(1.96 * np.std(s_arr, ddof=1) / math.sqrt(30)),
                "crn_fd_mean": float(np.mean(f_arr)),
                "max_ad_vs_fd_abs": ad_fd,
                "cor3_exact": float(cor3_sens[ev][pname]),
            }
            print(
                f"    d log P / d {pname:5s}: score={np.mean(s_arr):+.4f}+/-{summary['operator_score'][ev][pname]['score_ci95']:.4f} "
                f"(CRN-FD={np.mean(f_arr):+.4f}, max|AD-FD|={ad_fd:.2e}) | Cor3={cor3_sens[ev][pname]:+.4f}",
                flush=True,
            )
    summary["max_ad_vs_fd_abs"] = max_ad_fd_diff
    return summary


def main() -> None:
    device = torch.device("cpu")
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

    part_a = audit_a_quadratic_reliability_4d_ou(mdl4, phi4, case, t_eval)
    part_b = audit_b_score_sensitivity_4d_ou(mdl4, phi4, case, t_eval)

    out = {"part_a_quadratic_reliability": part_a, "part_b_score_sensitivity": part_b}
    out_path = ROOT / "results" / "revision" / "star_shaped_sensitivity_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} and paper/table_quadratic_risk.tex", flush=True)


if __name__ == "__main__":
    main()
