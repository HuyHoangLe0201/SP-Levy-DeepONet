"""Directional tail uniformity (Prop. 2), tail-calibrated single-run check, and Strang dt refinement audit."""

from __future__ import annotations

import argparse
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
sys.path.insert(0, str(ROOT))

from experiments.run_benchmark3_highdim_and_inverse import (  # noqa: E402
    TEST_CASES_ND,
    _make_test_nd_phi,
)
from experiments.run_rare_event_generation import (  # noqa: E402
    _mc_exceedance_stats,
    _simulate_4d_nl_strang_kanter_mc,
    _tail_conditioned_flow_sample_and_estimate,
)
from experiments.run_revision_multidim import (  # noqa: E402
    NL_TEST_CASES,
    _make_nl_phi,
)
from src.coupling_flow import AlphaConditionedCouplingFlow, NDOperatorInputs  # noqa: E402
from src.models_2d import Compactified2DGibbsDeepONet  # noqa: E402


def _eval_directional_rays(
    model: torch.nn.Module,
    phi: NDOperatorInputs,
    t_val: float,
    dim: int,
    rays_np: np.ndarray,
    radii_np: np.ndarray,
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
    betas = []
    log_cs = []
    for k in range(n_rays):
        slope, intercept = np.polyfit(log_r, lp[k], 1)
        betas.append(float(-slope))
        log_cs.append(float(intercept))
    betas_arr = np.asarray(betas, dtype=np.float64)
    logc_arr = np.asarray(log_cs, dtype=np.float64)
    return {
        "n_rays": int(n_rays),
        "r_min": float(radii_np[0]),
        "r_max": float(radii_np[-1]),
        "beta_min": float(np.min(betas_arr)),
        "beta_mean": float(np.mean(betas_arr)),
        "beta_max": float(np.max(betas_arr)),
        "beta_std": float(np.std(betas_arr, ddof=1)),
        "log_prefactor_std": float(np.std(logc_arr, ddof=1)),
    }


def run_fast_audits() -> tuple[dict, dict]:
    device = torch.device("cpu")
    nl_center = (0.15, 0.40, 0.65, 0.175, 1.66, 0.27)
    nl_scale = (0.35, 0.20, 0.20, 0.06, 0.20, 0.12)

    # 1. Directional tail uniformity across Benchmark 3 & Benchmark 4
    dir_rows = []
    rng_ou = np.random.default_rng(77)
    for d in (4, 6):
        ckpt = ROOT / "results" / "milestone3" / f"b3_{d}d_sp_levy_flow.pt"
        mdl = AlphaConditionedCouplingFlow(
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
        mdl.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        case = TEST_CASES_ND[0]
        phi = _make_test_nd_phi(case, d, device)
        rays = rng_ou.normal(size=(12, d))
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        radii = np.geomspace(20.0, 65.0, 20)
        stats = _eval_directional_rays(mdl, phi, 1.0, d, rays, radii)
        stats.update({"benchmark": "Coupled OU", "dim": d, "true_beta": float(d + case["alpha"])})
        dir_rows.append(stats)

    # 2D Coupled Duffing (Arch A)
    mdl_2d = Compactified2DGibbsDeepONet(
        num_sensors_per_axis=8,
        sensor_half_width=3.5,
        num_params=6,
        branch_hidden_dims=[64, 64],
        trunk_hidden_dims=[64, 64],
        latent_dim=48,
        fourier_features=16,
        ell=2.0,
        drift_degree_gamma=3,
        t_max=1.5,
        n_rad=42,
        n_ang=32,
    ).to(device)
    mdl_2d.load_state_dict(torch.load(ROOT / "results" / "revision" / "b4_2d_sp_levy_deeponet.pt", map_location=device, weights_only=True))
    case_nl = NL_TEST_CASES[0]
    phi_2d = _make_nl_phi(case_nl, 2, device)
    rays_2d = np.random.default_rng(709).normal(size=(16, 2))
    rays_2d /= np.linalg.norm(rays_2d, axis=1, keepdims=True)
    st_2d = _eval_directional_rays(mdl_2d, phi_2d, 1.5, 2, rays_2d, np.geomspace(6.0, 20.0, 16))
    st_2d.update({"benchmark": "Coupled Duffing", "dim": 2, "true_beta": float(2 + case_nl["alpha"] + 2.0)})
    dir_rows.append(st_2d)

    # 4D Coupled Duffing (Arch B)
    mdl_4d = AlphaConditionedCouplingFlow(
        dim=4,
        num_params=6,
        n_layers=4,
        branch_hidden_dims=[64, 64],
        coupling_hidden_dims=[64, 64],
        latent_dim=48,
        drift_degree_gamma=3,
        t_max=1.5,
        use_student_t_base=True,
        param_center=nl_center,
        param_scale=nl_scale,
    ).to(device)
    mdl_4d.load_state_dict(torch.load(ROOT / "results" / "revision" / "b5_4d_nl_sp_levy_flow.pt", map_location=device, weights_only=True))
    phi_4d = _make_nl_phi(case_nl, 4, device)
    rays_4d = np.random.default_rng(711).normal(size=(16, 4))
    rays_4d /= np.linalg.norm(rays_4d, axis=1, keepdims=True)
    st_4d = _eval_directional_rays(mdl_4d, phi_4d, 1.5, 4, rays_4d, np.geomspace(6.5, 18.0, 16))
    st_4d.update({"benchmark": "Coupled Duffing", "dim": 4, "true_beta": float(4 + case_nl["alpha"] + 2.0)})
    dir_rows.append(st_4d)

    dir_out = {"rows": dir_rows}
    dir_json = ROOT / "results" / "revision" / "directional_tail_uniformity.json"
    dir_json.write_text(json.dumps(dir_out, indent=2), encoding="utf-8")

    # Write plain-Roman LaTeX table paper/table_directional_tails.tex
    tex_lines = [
        r"\begin{table}[width=\linewidth,pos=!htbp]",
        r"\centering",
        r"\caption{Ray-wise directional tail exponents and prefactor variation across multi-dimensional benchmarks.}",
        r"\label{tab:directional_tails}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{5.2pt}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\relax Benchmark & Dim. & True $d{+}\kappa$ & Min $\hat{\beta}_k$ & Mean $\hat{\beta}_k$ & Max $\hat{\beta}_k$ & $\mathrm{SD}_k(\log\hat{C}_k)$ \\",
        r"\midrule",
    ]
    for r in dir_rows:
        tex_lines.append(
            f"\\relax {r['benchmark']} & {r['dim']}D & {r['true_beta']:.2f} & "
            f"{r['beta_min']:.3f} & {r['beta_mean']:.3f} & {r['beta_max']:.3f} & "
            f"{r['log_prefactor_std']:.3f} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{adjustbox}",
        r"\end{table}",
    ])
    (ROOT / "paper" / "table_directional_tails.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    # 2. Single-run evaluation of tail-calibrated 4D Duffing model matching rare_event_generation.py seed=2027
    mdl_tc = AlphaConditionedCouplingFlow(
        dim=4,
        num_params=6,
        n_layers=4,
        branch_hidden_dims=[64, 64],
        coupling_hidden_dims=[64, 64],
        latent_dim=48,
        drift_degree_gamma=3,
        t_max=1.5,
        use_student_t_base=True,
        param_center=nl_center,
        param_scale=nl_scale,
    ).to(device)
    mdl_tc.load_state_dict(torch.load(ROOT / "results" / "revision" / "b5_4d_nl_sp_levy_flow_tailcal.pt", map_location=device, weights_only=True))
    mdl_tc.eval()
    # Warm up one tiny pass before timing so allocation reflects steady inference matching baseline run
    _ = _tail_conditioned_flow_sample_and_estimate(mdl_tc, phi_4d, 1.0, [3.50, 13.00], n_gen=256, eta_def=0.05, seed=1)
    res_tc = _tail_conditioned_flow_sample_and_estimate(mdl_tc, phi_4d, 1.0, [3.50, 13.00], n_gen=16_384, eta_def=0.05, seed=2027)
    tc_summary = {
        "gen_time_s": float(res_tc["gen_time_s"]),
        "r0_latent": float(res_tc["r0_latent"]),
        "thresholds": res_tc["thresholds"],
    }
    tc_json = ROOT / "results" / "revision" / "tailcal_single_run.json"
    tc_json.write_text(json.dumps(tc_summary, indent=2), encoding="utf-8")

    print("=== DIRECTIONAL TAIL UNIFORMITY ===")
    for r in dir_rows:
        print(
            f"{r['benchmark']:16s} {r['dim']}D | true={r['true_beta']:.2f} | "
            f"min={r['beta_min']:.3f} mean={r['beta_mean']:.3f} max={r['beta_max']:.3f} | "
            f"sd(logC)={r['log_prefactor_std']:.4f}"
        )
    print("\n=== TAIL-CALIBRATED SINGLE RUN (seed=2027, N_gen=16384) ===")
    print(json.dumps(tc_summary, indent=2))
    return dir_out, tc_summary


def _worker_strang_chunk(args: tuple) -> tuple[np.ndarray, float]:
    tc, t_eval, n_paths, dt, seed = args
    return _simulate_4d_nl_strang_kanter_mc(tc, t_eval, n_paths=n_paths, dt=dt, chunk_size=n_paths, seed=seed)


def run_strang_dt_refinement() -> dict:
    tc4 = NL_TEST_CASES[0]
    t_eval = 1.0
    thresholds = [3.50, 5.50, 8.50, 13.00]
    n_total = 2_000_000
    n_workers = 8
    per_worker = n_total // n_workers

    # Load dt=0.005 baseline stats directly from rare_event_generation.json for exact provenance
    reg_json = json.loads((ROOT / "results" / "revision" / "rare_event_generation.json").read_text(encoding="utf-8"))
    dt005_stats = reg_json["app_4d_duffing"]["mc_2m"]["thresholds"]

    t0 = time.perf_counter()
    tasks = [(tc4, t_eval, per_worker, 0.0025, 1000 + w) for w in range(n_workers)]
    r_chunks = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for x_chunk, _ in ex.map(_worker_strang_chunk, tasks):
            r_chunks.append(np.linalg.norm(x_chunk, axis=1))
    wall_s = time.perf_counter() - t0
    r_all = np.concatenate(r_chunks, axis=0)
    stats_0025 = _mc_exceedance_stats(r_all, thresholds)
    for thr_key, st in stats_0025.items():
        thr = float(thr_key)
        mask = r_all >= thr
        cnt = int(np.sum(mask))
        st["excess_se"] = float(np.std(r_all[mask] - thr, ddof=1) / math.sqrt(max(cnt, 2))) if cnt > 1 else float("nan")
        st["p_ci95_half"] = 1.96 * st["p_se"]

    out = {
        "n_paths": n_total,
        "t_eval": t_eval,
        "b_nl": tc4["b"],
        "dt_0.005": {
            "dt": 0.005,
            "theoretical_r_max": float((tc4["b"] * 0.005) ** (-0.5)),
            "theoretical_excess_cap_13": float((tc4["b"] * 0.005) ** (-0.5) - 13.0),
            "thresholds": dt005_stats,
        },
        "dt_0.0025": {
            "dt": 0.0025,
            "wall_s": float(wall_s),
            "theoretical_r_max": float((tc4["b"] * 0.0025) ** (-0.5)),
            "theoretical_excess_cap_13": float((tc4["b"] * 0.0025) ** (-0.5) - 13.0),
            "observed_r_max": float(np.max(r_all)),
            "thresholds": stats_0025,
        },
    }
    out_path = ROOT / "results" / "revision" / "strang_dt_refinement.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== STRANG TIMESTEP REFINEMENT (dt=0.0025, {wall_s:.1f}s) ===")
    print(f"R_max theoretical: dt=0.005 -> {out['dt_0.005']['theoretical_r_max']:.3f} | dt=0.0025 -> {out['dt_0.0025']['theoretical_r_max']:.3f} (observed max {out['dt_0.0025']['observed_r_max']:.3f})")
    for th in thresholds:
        k = f"{th:.2f}"
        s1 = dt005_stats.get(k, {})
        s2 = stats_0025[k]
        print(
            f"r>={k}: dt=0.005 P={s1.get('p_exceed', float('nan')):.3e} Ex={s1.get('mean_excess', float('nan')):.3f} (hits={s1.get('count', -1)}) | "
            f"dt=0.0025 P={s2['p_exceed']:.3e} Ex={s2['mean_excess']:.3f}+/-{s2['excess_se']:.3f} (hits={s2['count']})"
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast-only", action="store_true")
    parser.add_argument("--mc-only", action="store_true")
    args = parser.parse_args()
    if args.fast_only:
        run_fast_audits()
    elif args.mc_only:
        run_strang_dt_refinement()
    else:
        run_fast_audits()
        run_strang_dt_refinement()


if __name__ == "__main__":
    main()
