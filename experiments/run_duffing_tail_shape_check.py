"""Multi-threshold 4D nonlinear Duffing tail-shape and discrete Strang-ceiling check.
Evaluates saved baseline (4-layer) and tail-calibrated (4-layer) SP-Levy-Flow models across
all five thresholds r in {2.20, 3.50, 5.50, 8.50, 13.00} (with r=2.20, 5.50, 8.50 as held-out
intermediate thresholds) over 30 replications, and compares against 2M-path Strang MC,
its discrete cubic half-step ceiling R_max = (b*dt)^(-1/2), and continuous CKM Pareto scaling r/(kappa-1).

Output: results/revision/duffing_tail_shape_check.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_rare_event_generation import _tail_conditioned_flow_sample_and_estimate
from experiments.run_revision_multidim import NL_TEST_CASES, _make_nl_phi
from src.coupling_flow import AlphaConditionedCouplingFlow
from src.utils import resolve_device


def main() -> None:
    device = resolve_device()
    rev_dir = ROOT / "results" / "revision"
    ref_json = json.loads((rev_dir / "rare_event_generation.json").read_text(encoding="utf-8"))
    cache = np.load(rev_dir / "_plot_cache" / "fig9_rare_event_cache.npz")
    mc4_ex_se = cache["mc4_ref_ex_se"]
    mc2m = ref_json["app_4d_duffing"]["mc_2m"]["thresholds"]

    tc = NL_TEST_CASES[0]
    phi4 = _make_nl_phi(tc, 4, device)
    kappa = float(tc["alpha"]) + 2.0  # alpha + gamma - 1 = 1.5 + 3 - 1 = 3.5
    dt_mc = 0.005
    r_max_strang = (float(tc["b"]) * dt_mc) ** (-0.5)

    nl_center = (0.15, 0.40, 0.65, 0.175, 1.66, 0.27)
    nl_scale = (0.35, 0.20, 0.20, 0.06, 0.20, 0.12)
    thrs = [2.20, 3.50, 5.50, 8.50, 13.00]
    n_reps = 30

    out = {
        "kappa": kappa,
        "dt_mc": dt_mc,
        "strang_halfstep_radial_ceiling": r_max_strang,
        "thresholds": {},
        "models": {},
    }

    for idx, r in enumerate(thrs):
        k = f"{r:.2f}"
        pareto_ex = r / (kappa - 1.0)
        mc_row = mc2m[k]
        out["thresholds"][k] = {
            "pareto_excess_theory": pareto_ex,
            "strang_max_possible_excess": max(0.0, r_max_strang - r),
            "mc2m_hits": int(mc_row["count"]),
            "mc2m_p": float(mc_row["p_exceed"]),
            "mc2m_p_se": float(mc_row["p_se"]),
            "mc2m_p_ci95": 1.96 * float(mc_row["p_se"]),
            "mc2m_ex": float(mc_row["mean_excess"]),
            "mc2m_ex_se": float(mc4_ex_se[idx]),
            "mc2m_ex_ci95": 1.96 * float(mc4_ex_se[idx]),
        }

    for label, ckpt in [
        ("baseline_4layer", rev_dir / "b5_4d_nl_sp_levy_flow.pt"),
        ("tailcal_4layer", rev_dir / "b5_4d_nl_sp_levy_flow_tailcal.pt"),
    ]:
        mdl = AlphaConditionedCouplingFlow(
            dim=4, num_params=6, n_layers=4, branch_hidden_dims=[64, 64],
            coupling_hidden_dims=[64, 64], latent_dim=48, drift_degree_gamma=3,
            t_max=1.5, param_center=nl_center, param_scale=nl_scale, use_student_t_base=True,
        ).to(device)
        mdl.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        mdl.eval()

        rep_p = {f"{r:.2f}": [] for r in thrs}
        rep_ex = {f"{r:.2f}": [] for r in thrs}
        rep_ess = {f"{r:.2f}": [] for r in thrs}
        for rep in range(n_reps):
            res = _tail_conditioned_flow_sample_and_estimate(
                mdl, phi4, t_val=1.0, r_thresholds=thrs, n_gen=16384, eta_def=0.05, seed=3001 + rep
            )
            for r in thrs:
                k = f"{r:.2f}"
                rep_p[k].append(float(res["thresholds"][k]["p_exceed"]))
                rep_ex[k].append(float(res["thresholds"][k]["mean_excess"]))
                rep_ess[k].append(float(res["thresholds"][k]["ess_tail"]))

        m_out = {}
        print(f"\n=== {label} ===", flush=True)
        for r in thrs:
            k = f"{r:.2f}"
            p_arr = np.asarray(rep_p[k], dtype=np.float64)
            ex_arr = np.asarray(rep_ex[k], dtype=np.float64)
            ess_arr = np.asarray(rep_ess[k], dtype=np.float64)
            p_m, p_sd = float(np.mean(p_arr)), float(np.std(p_arr, ddof=1))
            ex_m, ex_sd = float(np.mean(ex_arr)), float(np.std(ex_arr, ddof=1))
            p_ci = 1.96 * p_sd / math.sqrt(n_reps)
            ex_ci = 1.96 * ex_sd / math.sqrt(n_reps)
            ref = out["thresholds"][k]
            m_out[k] = {
                "p_mean": p_m,
                "p_ci95": p_ci,
                "p_rse_single_run": p_sd / max(p_m, 1e-30),
                "ex_mean": ex_m,
                "ex_ci95": ex_ci,
                "ess_tail_mean": float(np.mean(ess_arr)),
            }
            print(
                f"  r={k:5s} | IS P={p_m:.3e}+/-{p_ci:.2e} vs MC={ref['mc2m_p']:.3e}+/-{ref['mc2m_p_ci95']:.2e} | "
                f"Ex={ex_m:.3f}+/-{ex_ci:.3f} vs MC={ref['mc2m_ex']:.3f}+/-{ref['mc2m_ex_ci95']:.3f} "
                f"(Pareto={ref['pareto_excess_theory']:.2f}, StrangCap={ref['strang_max_possible_excess']:.2f})",
                flush=True,
            )
        out["models"][label] = m_out

    out_path = rev_dir / "duffing_tail_shape_check.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
