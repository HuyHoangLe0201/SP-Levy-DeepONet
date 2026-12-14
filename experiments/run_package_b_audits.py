"""Package B Zero-Retraining Verification Audits (from existing saved checkpoints):
  1. Audit B1: 30-replication statistical validation (95% CI, RSE, ESS, CV) for Rare-Event IS
     on 4D Duffing and 6D Transport vs. binomial MC uncertainty.
  2. Audit B2: Initial-condition consistency E_IC at t=0 (Gaussian, bimodal/skewed GMM, heavy Student-t)
     and strictly OOD parameter extrapolation (alpha < 1.30, lambda > 0.40, a < -1.50) on 1D OU.
  3. Audit B3: 2D polar Gauss-Legendre quadrature convergence across Q in {672..10,752} vs Q_ref=21,504.

Output: results/revision/package_b_audits.json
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

from experiments.run_benchmark0_ou import TEST_CASES as OU_CASES, make_test_phi as make_ou_phi
from experiments.run_benchmark1_duffing import TEST_CASES as DUFFING_CASES, make_test_phi as make_duff_phi
from experiments.run_benchmark3_highdim_and_inverse import TEST_CASES_ND, _make_test_nd_phi
from experiments.run_rare_event_generation import _tail_conditioned_flow_sample_and_estimate
from experiments.run_revision_multidim import NL_TEST_CASES, _make_nl_phi
from experiments.train_utils import aggregate_metrics, predict_on_grid
from src.compactification import inverse_x, log_abs_det_jacobian_x_wrt_u
from src.coupling_flow import AlphaConditionedCouplingFlow, NDOperatorInputs
from src.metrics import compute_all_metrics
from src.models import CompactifiedGibbsDeepONet, OperatorInputs
from src.models_2d import Compactified2DGibbsDeepONet, radial_polar_quadrature_2d
from src.reference_solvers import analytical_ou_pdf
from src.utils import composite_gauss_legendre_1d


def run_audit_b1_rare_events(device: torch.device) -> dict:
    print("\n=== Audit B1: 30-Replication Rare-Event Statistical Validation ===", flush=True)
    rev_dir = ROOT / "results" / "revision"
    m3_dir = ROOT / "results" / "milestone3"
    ref_json = json.loads((rev_dir / "rare_event_generation.json").read_text(encoding="utf-8"))

    # 4D Nonlinear Duffing
    nl_center = (0.15, 0.40, 0.65, 0.175, 1.66, 0.27)
    nl_scale = (0.35, 0.20, 0.20, 0.06, 0.20, 0.12)
    mdl4 = AlphaConditionedCouplingFlow(
        dim=4, num_params=6, n_layers=4, branch_hidden_dims=[64, 64],
        coupling_hidden_dims=[64, 64], latent_dim=48, drift_degree_gamma=3,
        t_max=1.5, param_center=nl_center, param_scale=nl_scale, use_student_t_base=True,
    ).to(device)
    mdl4.load_state_dict(torch.load(rev_dir / "b5_4d_nl_sp_levy_flow.pt", map_location=device, weights_only=True))
    mdl4.eval()
    phi4 = _make_nl_phi(NL_TEST_CASES[0], 4, device)

    # 6D Anomalous Transport
    mdl6 = AlphaConditionedCouplingFlow(
        dim=6, num_params=6, n_layers=4, branch_hidden_dims=[64, 64],
        coupling_hidden_dims=[64, 64], latent_dim=48, drift_degree_gamma=1,
        t_max=1.5, use_student_t_base=True,
    ).to(device)
    mdl6.load_state_dict(torch.load(m3_dir / "b3_6d_sp_levy_flow.pt", map_location=device, weights_only=True))
    mdl6.eval()
    phi6 = _make_test_nd_phi(TEST_CASES_ND[0], 6, device)

    n_reps = 30
    configs = [
        ("app_4d_duffing", mdl4, phi4, [3.50, 13.00]),
        ("app_6d_transport", mdl6, phi6, [8.00, 75.00]),
    ]

    out = {"n_replications": n_reps, "n_gen_per_rep": 16384}
    for app_key, mdl, phi, thrs in configs:
        rep_p = {f"{r:.2f}": [] for r in thrs}
        rep_ex = {f"{r:.2f}": [] for r in thrs}
        rep_ess_tail = {f"{r:.2f}": [] for r in thrs}
        global_ess_list = []
        global_w_cv_list = []

        for rep in range(n_reps):
            res_rep = _tail_conditioned_flow_sample_and_estimate(
                mdl, phi, t_val=1.0, r_thresholds=thrs, n_gen=16384, eta_def=0.05, seed=3001 + rep
            )
            w = res_rep["weights"]
            w_mean = float(np.mean(w))
            w_std = float(np.std(w, ddof=1))
            global_w_cv_list.append(w_std / max(w_mean, 1e-30))
            global_ess_list.append(float((np.sum(w) ** 2) / max(np.sum(w * w), 1e-30)))
            for r in thrs:
                k = f"{r:.2f}"
                rep_p[k].append(float(res_rep["thresholds"][k]["p_exceed"]))
                rep_ex[k].append(float(res_rep["thresholds"][k]["mean_excess"]))
                rep_ess_tail[k].append(float(res_rep["thresholds"][k]["ess_tail"]))

        app_summary = {
            "global_weight_cv_mean": float(np.mean(global_w_cv_list)),
            "global_ess_mean": float(np.mean(global_ess_list)),
            "thresholds": {},
        }
        for r in thrs:
            k = f"{r:.2f}"
            p_arr = np.asarray(rep_p[k], dtype=np.float64)
            ex_arr = np.asarray(rep_ex[k], dtype=np.float64)
            ess_arr = np.asarray(rep_ess_tail[k], dtype=np.float64)

            p_mean = float(np.mean(p_arr))
            p_sd_run = float(np.std(p_arr, ddof=1))
            p_ci95 = float(1.96 * p_sd_run / math.sqrt(n_reps))
            p_rse_run = float(p_sd_run / max(p_mean, 1e-30))

            ex_valid = ex_arr[np.isfinite(ex_arr)]
            ex_mean = float(np.mean(ex_valid))
            ex_sd_run = float(np.std(ex_valid, ddof=1))
            ex_ci95 = float(1.96 * ex_sd_run / math.sqrt(len(ex_valid)))

            mc2m = ref_json[app_key]["mc_2m"]["thresholds"][k]
            mc100k = ref_json[app_key]["mc_100k"]["thresholds"][k]

            app_summary["thresholds"][k] = {
                "sp_is_p_mean": p_mean,
                "sp_is_p_sd_single_run": p_sd_run,
                "sp_is_p_ci95_halfwidth": p_ci95,
                "sp_is_p_rse_single_run": p_rse_run,
                "sp_is_ex_mean": ex_mean,
                "sp_is_ex_sd_single_run": ex_sd_run,
                "sp_is_ex_ci95_halfwidth": ex_ci95,
                "sp_is_ess_tail_mean": float(np.mean(ess_arr)),
                "sp_is_ess_tail_min": float(np.min(ess_arr)),
                "mc2m_count": int(mc2m["count"]),
                "mc2m_p": float(mc2m["p_exceed"]),
                "mc2m_p_ci95_halfwidth": float(1.96 * mc2m["p_se"]),
                "mc2m_p_rse": float(mc2m["rel_se"]),
                "mc2m_ex": float(mc2m["mean_excess"]),
                "mc100k_count": int(mc100k["count"]),
                "mc100k_p": float(mc100k["p_exceed"]),
                "mc100k_p_rse": float(mc100k["rel_se"]),
            }
            s = app_summary["thresholds"][k]
            print(
                f"  [{app_key} r={k}] SP-IS P={s['sp_is_p_mean']:.3e} +/- {s['sp_is_p_ci95_halfwidth']:.2e} "
                f"(RSE={100*s['sp_is_p_rse_single_run']:.1f}%, ESS_tail={s['sp_is_ess_tail_mean']:.1f}) | "
                f"Ex={s['sp_is_ex_mean']:.3f} +/- {s['sp_is_ex_ci95_halfwidth']:.3f} | "
                f"MC2M hits={s['mc2m_count']} P={s['mc2m_p']:.3e} +/- {s['mc2m_p_ci95_halfwidth']:.2e} (RSE={100*s['mc2m_p_rse']:.1f}%)",
                flush=True,
            )
        out[app_key] = app_summary
    return out


def _eval_ic_profile_tv(
    mdl: CompactifiedGibbsDeepONet,
    phi: OperatorInputs,
    p0_fn,
    x_grid: np.ndarray,
    device: torch.device,
) -> float:
    p_pred, _ = predict_on_grid(mdl, phi, x_grid, 0.0, device=device)
    p_true = p0_fn(x_grid)
    tv = 0.5 * float(np.trapezoid(np.abs(p_pred - p_true), x_grid))
    return tv


def _make_custom_ic_phi(
    p0_fn,
    a: float,
    b: float,
    D: float,
    alpha: float,
    lam: float,
    device: torch.device,
) -> OperatorInputs:
    xg = np.linspace(-5.0, 5.0, 64)
    p0_s = torch.tensor(p0_fn(xg)[None, :], dtype=torch.float32, device=device)
    params = torch.tensor([[a, b, D, alpha, lam]], dtype=torch.float32, device=device)
    return OperatorInputs(p0_sensors=p0_s, params=params)


def run_audit_b2_ic_and_ood(device: torch.device) -> dict:
    print("\n=== Audit B2: Initial-Condition E_IC & OOD Parameter Extrapolation ===", flush=True)
    m1_dir = ROOT / "results" / "milestone1"
    x_eval = np.linspace(-12.0, 12.0, 601)

    b0_mdl = CompactifiedGibbsDeepONet(
        num_sensors=64, branch_hidden_dims=[80, 80], trunk_hidden_dims=[80, 80],
        latent_dim=48, fourier_features=16, ell=2.0, drift_degree_gamma=1,
        t_max=1.5, n_quadrature=128, tail_exponent_correction=False,
    ).to(device)
    b0_mdl.load_state_dict(torch.load(m1_dir / "b0_sp_levy_deeponet.pt", map_location=device, weights_only=True))
    b0_mdl.eval()

    b1_mdl = CompactifiedGibbsDeepONet(
        num_sensors=64, branch_hidden_dims=[80, 80], trunk_hidden_dims=[80, 80],
        latent_dim=48, fourier_features=16, ell=2.0, drift_degree_gamma=3,
        t_max=2.0, n_quadrature=128, tail_exponent_correction=False,
    ).to(device)
    b1_mdl.load_state_dict(torch.load(m1_dir / "b1_sp_levy_deeponet.pt", map_location=device, weights_only=True))
    b1_mdl.eval()

    # 2A: Initial-condition consistency E_IC = sup TV(p_hat(.,0), p_0)
    b0_ic_tvs = []
    for c in OU_CASES:
        phi = make_ou_phi(c, 64, 5.0, device)
        p0_fn = lambda x, m=c["m0"], s=c["s0"]: np.exp(-0.5 * ((x - m) / s) ** 2) / (math.sqrt(2.0 * math.pi) * s)
        b0_ic_tvs.append(_eval_ic_profile_tv(b0_mdl, phi, p0_fn, x_eval, device))

    b1_ic_tvs = []
    for c in DUFFING_CASES:
        phi = make_duff_phi(c, 64, 5.0, device)
        p0_fn = lambda x, m=c["m0"], s=c["s0"]: np.exp(-0.5 * ((x - m) / s) ** 2) / (math.sqrt(2.0 * math.pi) * s)
        b1_ic_tvs.append(_eval_ic_profile_tv(b1_mdl, phi, p0_fn, x_eval, device))

    # Unseen bimodal & skewed GMM initial profiles on B0
    gmm_specs = [
        (0.50, -0.70, 0.55, 0.70, 0.55),
        (0.35, -0.65, 0.50, 0.70, 0.65),
        (0.68, -0.45, 0.45, 0.80, 0.75),
    ]
    gmm_ic_tvs = []
    for w1, m1, s1, m2, s2 in gmm_specs:
        p0_fn = lambda x, w=w1, a1=m1, sd1=s1, a2=m2, sd2=s2: (
            w * np.exp(-0.5 * ((x - a1) / sd1) ** 2) / (math.sqrt(2.0 * math.pi) * sd1)
            + (1.0 - w) * np.exp(-0.5 * ((x - a2) / sd2) ** 2) / (math.sqrt(2.0 * math.pi) * sd2)
        )
        phi_g = _make_custom_ic_phi(p0_fn, a=-1.0, b=0.0, D=0.20, alpha=1.50, lam=0.30, device=device)
        gmm_ic_tvs.append(_eval_ic_profile_tv(b0_mdl, phi_g, p0_fn, x_eval, device))

    # Heavy-tailed Student-t (beta0 = 1.20) initial density evaluated directly on b0_mdl (tests sensor-only limitation at t=0)
    beta0 = 1.20
    s0_t = 0.60
    c_stud = math.gamma(0.5 * (beta0 + 1.0)) / (math.gamma(0.5 * beta0) * math.sqrt(math.pi * beta0) * s0_t)
    p0_stud = lambda x: c_stud * ((1.0 + ((x / s0_t) ** 2) / beta0) ** (-0.5 * (beta0 + 1.0)))
    phi_stud = _make_custom_ic_phi(p0_stud, a=-1.0, b=0.0, D=0.20, alpha=1.60, lam=0.30, device=device)
    heavy_ic_tv = _eval_ic_profile_tv(b0_mdl, phi_stud, p0_stud, x_eval, device)

    ic_summary = {
        "b0_ou_max_tv": float(max(b0_ic_tvs)),
        "b0_ou_mean_tv": float(np.mean(b0_ic_tvs)),
        "b1_duffing_max_tv": float(max(b1_ic_tvs)),
        "b1_duffing_mean_tv": float(np.mean(b1_ic_tvs)),
        "unseen_skewed_bimodal_gmm_max_tv": float(max(gmm_ic_tvs)),
        "unseen_skewed_bimodal_gmm_mean_tv": float(np.mean(gmm_ic_tvs)),
        "heavy_student_t_beta120_tv": float(heavy_ic_tv),
    }
    print(f"  [IC E_IC] B0_max={ic_summary['b0_ou_max_tv']:.4f}, B1_max={ic_summary['b1_duffing_max_tv']:.4f}, "
          f"GMM_max={ic_summary['unseen_skewed_bimodal_gmm_max_tv']:.4f}, Student-t(1.2)={ic_summary['heavy_student_t_beta120_tv']:.4f}", flush=True)

    # 2B: Strictly OOD parameter extrapolation on B0 (trained on a in [-1.5,-0.5], D in [0.10,0.40], alpha in [1.30,2.00], lam in [0.00,0.40])
    ood_cases = [
        {"name": "OOD_Alpha120", "a": -1.0, "D": 0.20, "alpha": 1.20, "lam": 0.30, "m0": 0.0, "s0": 0.60},
        {"name": "OOD_Lambda055", "a": -1.0, "D": 0.20, "alpha": 1.50, "lam": 0.55, "m0": 0.0, "s0": 0.60},
        {"name": "OOD_Drift180", "a": -1.8, "D": 0.20, "alpha": 1.50, "lam": 0.30, "m0": 0.0, "s0": 0.60},
    ]
    t_evals = [0.5, 1.0, 1.5]
    ood_results = {}
    all_ood_rows = []
    for oc in ood_cases:
        phi = make_ou_phi(oc, 64, 5.0, device)
        rows_c = []
        for tv in t_evals:
            p_ref = analytical_ou_pdf(x_eval, tv, -oc["a"], oc["D"], oc["alpha"], oc["lam"], (1.0,), (oc["m0"],), (oc["s0"],))
            p_pred, mw = predict_on_grid(b0_mdl, phi, x_eval, tv, device=device)
            met = compute_all_metrics(x_eval, p_pred, p_ref, kappa_true=oc["alpha"], tail_range=(1e-6, 1e-2), whole_space_mass=mw)
            rows_c.append(met)
            all_ood_rows.append(met)
        agg = aggregate_metrics(rows_c)
        ood_results[oc["name"]] = agg
        print(f"  [{oc['name']:14s}] MV={agg['mass_violation']:.2e} | TV={agg['tv_dist']:.4f} | KL={agg['kl_div']:.4f} | TailRelL2={agg['tail_rel_l2']:.4f} | ExpErr={agg['tail_exp_err']:.3f}", flush=True)

    return {"ic_consistency": ic_summary, "ood_cases": ood_results, "ood_overall": aggregate_metrics(all_ood_rows)}


def run_audit_b3_2d_quadrature() -> dict:
    print("\n=== Audit B3: 2D Polar Gauss-Legendre Quadrature Convergence ===", flush=True)
    rev_dir = ROOT / "results" / "revision"
    mdl2d = Compactified2DGibbsDeepONet(
        num_sensors_per_axis=8, sensor_half_width=3.5, num_params=6,
        branch_hidden_dims=[64, 64], trunk_hidden_dims=[64, 64],
        latent_dim=48, fourier_features=16, ell=2.0, drift_degree_gamma=3,
        t_max=1.5, n_rad=42, n_ang=32,
    )
    mdl2d.load_state_dict(torch.load(rev_dir / "b4_2d_sp_levy_deeponet.pt", map_location="cpu", weights_only=True))
    mdl2d = mdl2d.to(torch.float64).eval()

    grids = [(28, 24), (42, 32), (63, 48), (84, 64), (112, 96)]
    ref_grid = (168, 128)  # 21,504 nodes

    def _compute_log_z_on_grid(phi64: NDOperatorInputs, t_val: float, n_rad: int, n_ang: int) -> float:
        u_q, w_q = radial_polar_quadrature_2d(n_rad=n_rad, n_ang=n_ang, device=torch.device("cpu"), dtype=torch.float64)[:2]
        mdl2d.gl_u = u_q
        mdl2d.gl_w_polar = w_q
        t_t = torch.tensor([[[t_val]]], dtype=torch.float64)
        lz, _ = mdl2d.compute_log_z_and_weights(t_t, phi64)
        return float(lz.item())

    t_val = 1.5
    z_ref_map = {}
    with torch.no_grad():
        for tc in NL_TEST_CASES:
            phi = _make_nl_phi(tc, 2, torch.device("cpu"))
            phi64 = NDOperatorInputs(phi.m0.to(torch.float64), phi.s0.to(torch.float64), phi.params.to(torch.float64))
            z_ref_map[tc["name"]] = _compute_log_z_on_grid(phi64, t_val, *ref_grid)

        rows = []
        for nr, na in grids:
            nq = nr * na
            errs = []
            for tc in NL_TEST_CASES:
                phi = _make_nl_phi(tc, 2, torch.device("cpu"))
                phi64 = NDOperatorInputs(phi.m0.to(torch.float64), phi.s0.to(torch.float64), phi.params.to(torch.float64))
                lz_q = _compute_log_z_on_grid(phi64, t_val, nr, na)
                lz_ref = z_ref_map[tc["name"]]
                errs.append(abs(math.expm1(lz_ref - lz_q)))
            row = {"n_rad": nr, "n_ang": na, "n_quad": nq, "max_rel_z_err": float(max(errs)), "mean_rel_z_err": float(np.mean(errs))}
            rows.append(row)
            print(f"  [2D Polar Q={nq:5d} ({nr}x{na})] max|Z_ref/Z_Q - 1| = {row['max_rel_z_err']:.3e} (mean={row['mean_rel_z_err']:.3e})", flush=True)

    return {"ref_grid": {"n_rad": ref_grid[0], "n_ang": ref_grid[1], "n_quad": ref_grid[0] * ref_grid[1]}, "rows": rows}


def main() -> None:
    device = torch.device("cpu")
    res = {
        "audit_b1_rare_events_30rep": run_audit_b1_rare_events(device),
        "audit_b2_ic_and_ood": run_audit_b2_ic_and_ood(device),
        "audit_b3_2d_quadrature": run_audit_b3_2d_quadrature(),
    }
    out_path = ROOT / "results" / "revision" / "package_b_audits.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved Package B audits to {out_path}", flush=True)


if __name__ == "__main__":
    main()
