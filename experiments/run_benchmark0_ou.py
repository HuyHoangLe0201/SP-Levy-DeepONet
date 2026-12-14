"""Benchmark 0: Parametric 1D alpha-Stable Ornstein-Uhlenbeck (Analytical Fourier Reference)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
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
from experiments.train_utils import (  # noqa: E402
    aggregate_metrics,
    compute_rank_thresholds,
    format_ranked_cell,
    predict_on_grid,
    train_operator_model,
)
from src.baselines import (  # noqa: E402
    AdaptiveStudentTFlowOperator,
    CauchyBaseFlowOperator,
    GMDOperator,
    GaussianBaseFlowOperator,
    LevyScorePINNOperator,
    SMMOperator,
    ScorePINNOperator,
)
from src.metrics import compute_all_metrics  # noqa: E402
from src.models import (  # noqa: E402
    BoxTruncatedGibbsDeepONet,
    CompactifiedGibbsDeepONet,
    OperatorInputs,
    SoftPenaltyPIDeepONet,
)
from src.reference_solvers import analytical_ou_pdf  # noqa: E402
from src.utils import resolve_device, set_seed  # noqa: E402


TEST_CASES = [
    {"name": "OU_Gauss_1", "a": -1.0, "D": 0.30, "alpha": 2.0, "lam": 0.0, "m0": 0.4, "s0": 0.55},
    {"name": "OU_Gauss_2", "a": -0.7, "D": 0.20, "alpha": 2.0, "lam": 0.0, "m0": -0.5, "s0": 0.70},
    {"name": "OU_Levy_15_A", "a": -1.0, "D": 0.15, "alpha": 1.5, "lam": 0.30, "m0": 0.0, "s0": 0.60},
    {"name": "OU_Levy_15_B", "a": -0.8, "D": 0.25, "alpha": 1.5, "lam": 0.35, "m0": 0.6, "s0": 0.50},
    {"name": "OU_Levy_13_Ext", "a": -1.1, "D": 0.12, "alpha": 1.35, "lam": 0.38, "m0": -0.4, "s0": 0.65},
    {"name": "OU_Levy_18_Mild", "a": -0.9, "D": 0.35, "alpha": 1.8, "lam": 0.20, "m0": 0.2, "s0": 0.80},
]


def make_test_phi(case: dict[str, float], num_sensors: int, sensor_hw: float, device: torch.device) -> OperatorInputs:
    xs = torch.linspace(-sensor_hw, sensor_hw, num_sensors, device=device)
    m0, s0 = case["m0"], case["s0"]
    p0 = torch.exp(-0.5 * ((xs - m0) / s0) ** 2) / (math.sqrt(2.0 * math.pi) * s0)
    params = torch.tensor([[case["a"], 0.0, case["D"], case["alpha"], case["lam"]]], dtype=torch.float32, device=device)
    return OperatorInputs(p0_sensors=p0.unsqueeze(0), params=params)


def _write_table0_latex(summary_rows: list[dict[str, float | str]], out_path: Path) -> None:
    metric_specs = [
        ("mass_violation", lambda v: f"{v:.2e}"),
        ("negativity_rate", lambda v: f"{100.0 * v:.2f}"),
        ("tv_dist", lambda v: f"{v:.4f}"),
        ("kl_div", lambda v: f"{v:.4f}"),
        ("wasserstein_1", lambda v: f"{v:.4f}"),
        ("tail_rel_l2", lambda v: f"{v:.4f}"),
        ("tail_exp_err", lambda v: f"{v:.3f}"),
    ]
    ranks = compute_rank_thresholds(summary_rows, metric_specs)

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{\textbf{Benchmark 0 summary on Parametric 1D $\alpha$-stable Ornstein--Uhlenbeck operator across 6 parameter regimes ($\alpha \in [1.35, 2.0]$).} Best result per column in \textbf{bold}, second best \underline{underlined} when unique. Our \texttt{SP-Levy-DeepONet} matches exact Fourier densities across core and tail regimes while sub-Gaussian and uncalibrated baselines fail in heavy tails.}",
        r"\label{tab:benchmark0_ou}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\relax Method & Mass Viol.\ $\downarrow$ & Neg.\ (\%) $\downarrow$ & TV $\downarrow$ & KL $\downarrow$ & $W_1$ $\downarrow$ & Tail Rel.\ $L^2$ $\downarrow$ & Tail Exp.\ Err.\ $\downarrow$ \\",
        r"\midrule",
    ]
    for r in summary_rows:
        is_ours = r["model"] == "SP-Levy-DeepONet"
        prefix = r"\rowcolor{gray!10} " if is_ours else r"\relax "
        m = str(r["model"])
        cells = [format_ranked_cell(float(r[k]), k, fn, ranks) for k, fn in metric_specs]
        lines.append(f"{prefix}{m} & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{adjustbox}",
        r"\end{table}",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=450)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--n-t", type=int, default=5)
    parser.add_argument("--n-x", type=int, default=32)
    parser.add_argument("--n-local", type=int, default=12)
    parser.add_argument("--n-bulk", type=int, default=24)
    parser.add_argument("--ic-warmup", type=int, default=350)
    parser.add_argument("--only-ours", action="store_true")
    parser.add_argument("--reuse-cached", action="store_true")
    parser.add_argument("--retrain-models", type=str, default="")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device("cuda")
    out_dir = ROOT / "results" / "milestone1"
    out_dir.mkdir(parents=True, exist_ok=True)

    param_ranges = {
        "a": (-1.5, -0.5),
        "b": (0.0, 0.0),
        "D": (0.10, 0.40),
        "alpha": (1.30, 2.00),
        "lambda_jump": (0.00, 0.40),
    }
    t_max = 1.5
    num_sensors = 64
    sensor_hw = 5.0

    models = {
        "SP-Levy-DeepONet": CompactifiedGibbsDeepONet(
            num_sensors=num_sensors,
            branch_hidden_dims=[80, 80],
            trunk_hidden_dims=[80, 80],
            latent_dim=48,
            fourier_features=16,
            ell=2.0,
            drift_degree_gamma=1,
            t_max=t_max,
            n_quadrature=128,
            tail_exponent_correction=False,
        ),
    }
    ou_center = (-1.0, 0.0, 0.25, 1.65, 0.20)
    ou_scale = (0.5, 1.0, 0.15, 0.35, 0.20)
    if not args.only_ours:
        models["Levy-Score-Operator"] = LevyScorePINNOperator(
            num_sensors=num_sensors,
            branch_hidden_dims=[80, 80],
            trunk_hidden_dims=[80, 80],
            latent_dim=48,
            fourier_features=16,
            ell=2.0,
            t_max=t_max,
            n_quadrature=128,
            param_center=ou_center,
            param_scale=ou_scale,
        )
        models["Adaptive-t-Flow"] = AdaptiveStudentTFlowOperator(
            num_sensors=num_sensors,
            branch_hidden_dims=[80, 80],
            trunk_hidden_dims=[80, 80],
            latent_dim=48,
            n_radial=8,
            t_max=t_max,
            param_center=ou_center,
            param_scale=ou_scale,
        )
        models["SMM-Operator"] = SMMOperator(
            num_sensors=num_sensors,
            branch_hidden_dims=[80, 80],
            trunk_hidden_dims=[80, 80],
            latent_dim=48,
            n_components=12,
            t_max=t_max,
            param_center=ou_center,
            param_scale=ou_scale,
        )
        models["Score-PINN-Operator"] = ScorePINNOperator(
            num_sensors=num_sensors,
            branch_hidden_dims=[80, 80],
            trunk_hidden_dims=[80, 80],
            latent_dim=48,
            fourier_features=16,
            ell=2.0,
            t_max=t_max,
            n_quadrature=128,
            param_center=ou_center,
            param_scale=ou_scale,
        )
        models["Fractional-KRnet"] = CauchyBaseFlowOperator(
            num_sensors=num_sensors,
            branch_hidden_dims=[80, 80],
            trunk_hidden_dims=[80, 80],
            latent_dim=48,
            n_radial=8,
            t_max=t_max,
            param_center=ou_center,
            param_scale=ou_scale,
        )
        models["PAPS-GMD"] = GMDOperator(
            num_sensors=num_sensors,
            branch_hidden_dims=[80, 80],
            trunk_hidden_dims=[80, 80],
            latent_dim=48,
            n_components=12,
            t_max=t_max,
            param_center=ou_center,
            param_scale=ou_scale,
        )
        models["Transition-CNF"] = GaussianBaseFlowOperator(
            num_sensors=num_sensors,
            branch_hidden_dims=[80, 80],
            trunk_hidden_dims=[80, 80],
            latent_dim=48,
            n_radial=8,
            t_max=t_max,
            param_center=ou_center,
            param_scale=ou_scale,
        )
        models["Box-Truncated-Log"] = BoxTruncatedGibbsDeepONet(
            num_sensors=num_sensors,
            branch_hidden_dims=[80, 80],
            trunk_hidden_dims=[80, 80],
            latent_dim=48,
            fourier_features=16,
            box_half_width=4.0,
            t_max=t_max,
            n_quadrature=128,
        )
        models["Soft-Penalty-DeepONet"] = SoftPenaltyPIDeepONet(
            num_sensors=num_sensors,
            branch_hidden_dims=[80, 80],
            trunk_hidden_dims=[80, 80],
            latent_dim=48,
            fourier_features=16,
            coord_scale=4.0,
            t_max=t_max,
        )

    prev_times: dict[str, float] = {}
    sum_json = out_dir / "benchmark0_ou_summary.json"
    if sum_json.exists():
        prev_data = json.loads(sum_json.read_text(encoding="utf-8"))
        for r in prev_data.get("summary", []):
            prev_times[r["model"]] = float(r["train_time_s"])

    train_stats: dict[str, dict] = {}
    cached_m1 = {"SP-Levy-DeepONet", "Box-Truncated-Log", "Soft-Penalty-DeepONet"}
    retrain_set = {s.strip() for s in args.retrain_models.split(",") if s.strip()}
    for name, mdl in models.items():
        if args.plot_only and name == "Soft-Penalty-DeepONet":
            continue
        ckpt_path = out_dir / f"b0_{name.lower().replace('-', '_')}.pt"
        force_retrain = bool(retrain_set) and (name in retrain_set)
        if not force_retrain and (args.plot_only or args.eval_only or args.reuse_cached or bool(retrain_set)):
            if ckpt_path.exists() and (name in prev_times or name in cached_m1):
                mdl.to(device)
                mdl.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
                mdl.eval()
                train_stats[name] = {"train_time_s": prev_times.get(name, 0.0)}
                print(f"[B0/{name}] Loaded cached checkpoint {ckpt_path.name}", flush=True)
                continue
        set_seed(args.seed)
        stats = train_operator_model(
            model=mdl,
            model_name=f"B0/{name}",
            param_ranges=param_ranges,
            t_max=t_max,
            is_ou=True,
            epochs=args.epochs,
            batch_size=args.batch_size,
            n_t=args.n_t,
            n_x=args.n_x,
            lr=1.5e-3,
            lambda_ic=20.0,
            eps=0.05,
            n_local=args.n_local,
            n_bulk=args.n_bulk,
            omega=0.5,
            sensor_half_width=sensor_hw,
            num_sensors=num_sensors,
            ic_warmup_steps=args.ic_warmup,
            device=device,
        )
        train_stats[name] = stats
        torch.save(mdl.state_dict(), ckpt_path)

    # Evaluate across all test cases & times
    x_eval = np.linspace(-12.0, 12.0, 601)
    t_evals = [0.5, 1.0, 1.5]
    summary_rows: list[dict[str, float | str]] = []
    if not args.plot_only:
        all_rows: list[dict[str, float | str]] = []
        for name, mdl in models.items():
            model_rows = []
            for case in TEST_CASES:
                phi = make_test_phi(case, num_sensors, sensor_hw, device)
                kappa_true = case["alpha"] if (case["lam"] > 0.0 and case["alpha"] < 2.0) else None
                for t_val in t_evals:
                    p_true = analytical_ou_pdf(
                        x_eval, t=t_val, ou_rate=-case["a"], D=case["D"],
                        alpha=case["alpha"], lambda_jump=case["lam"],
                        p0_weights=(1.0,), p0_means=(case["m0"],), p0_stds=(case["s0"],),
                    )
                    p_pred, mass_50 = predict_on_grid(mdl, phi, x_eval, t_val, device=device)
                    m = compute_all_metrics(
                        x_eval, p_pred, p_true, kappa_true=kappa_true,
                        tail_range=(1.0e-6, 1.0e-2), whole_space_mass=mass_50,
                    )
                    row = {"model": name, "case": case["name"], "t": t_val, **m}
                    all_rows.append(row)
                    model_rows.append(m)
            agg = aggregate_metrics(model_rows)
            summary_rows.append({"model": name, "train_time_s": train_stats[name]["train_time_s"], **agg})

        csv_path = out_dir / "benchmark0_ou_metrics.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

        with (out_dir / "benchmark0_ou_summary.json").open("w", encoding="utf-8") as f:
            json.dump({"args": vars(args), "summary": summary_rows}, f, indent=2)

        _write_table0_latex(summary_rows, out_dir / "table0_benchmark0_ou.tex")

    # Plot Figure 3: 2x2 Benchmark 0 Analytical, Continuum & OOD/Remark 1 Master Plate
    import copy
    import matplotlib.patheffects as pe
    import matplotlib.ticker as mticker
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    from matplotlib.lines import Line2D

    case_fig = TEST_CASES[2]  # alpha=1.5, lam=0.30
    phi_fig = make_test_phi(case_fig, num_sensors, sensor_hw, device)
    t_fig = 1.5
    p_true_fig = analytical_ou_pdf(
        x_eval, t=t_fig, ou_rate=-case_fig["a"], D=case_fig["D"],
        alpha=case_fig["alpha"], lambda_jump=case_fig["lam"],
        p0_weights=(1.0,), p0_means=(case_fig["m0"],), p0_stds=(case_fig["s0"],),
    )

    plot_order = [
        "SP-Levy-DeepONet",
        "Levy-Score-Operator",
        "Adaptive-t-Flow",
        "SMM-Operator",
        "Score-PINN-Operator",
        "Fractional-KRnet",
        "PAPS-GMD",
        "Transition-CNF",
        "Box-Truncated-Log",
    ]
    preds_fig: dict[str, np.ndarray] = {}
    for name in plot_order:
        if name in models:
            preds_fig[name], _ = predict_on_grid(models[name], phi_fig, x_eval, t_fig, device=device)

    # 3-seed local tail exponent band from saved Benchmark 0 checkpoints
    sp_seed_preds = [preds_fig["SP-Levy-DeepONet"]]
    for sd_name in ("b0_sp_levy_deeponet_seed142.pt", "b0_sp_levy_deeponet_seed242.pt"):
        sd_path = ROOT / "results" / "revision" / sd_name
        if sd_path.exists():
            m_sd = copy.deepcopy(models["SP-Levy-DeepONet"]).to(device)
            m_sd.load_state_dict(torch.load(sd_path, map_location=device, weights_only=True))
            m_sd.eval()
            p_sd, _ = predict_on_grid(m_sd, phi_fig, x_eval, t_fig, device=device)
            sp_seed_preds.append(p_sd)

    # Deterministic cache for 2D (alpha, |x|) continuum landscape & cross-sections
    fig3_cache_path = ROOT / "results" / "revision" / "_plot_cache" / "fig3_ou_cache.npz"
    fig3_cache_path.parent.mkdir(parents=True, exist_ok=True)
    need_c3 = True
    if fig3_cache_path.exists():
        c3 = np.load(fig3_cache_path)
        if int(c3.get("schema_version", 0)) == 3:
            x_tail_2d = c3["x_tail_2d"]
            alpha_grid_2d = c3["alpha_grid_2d"]
            p_pred_2d = c3["p_pred_2d"]
            p_true_2d = c3["p_true_2d"]
            slice_alphas = c3["slice_alphas"]
            p_pred_slices = c3["p_pred_slices"]
            p_true_slices = c3["p_true_slices"]
            need_c3 = False
    if need_c3:
        x_tail_2d = np.linspace(2.6, 12.0, 96)
        alpha_grid_2d = np.linspace(1.32, 1.94, 29)
        p_pred_2d = np.zeros((len(alpha_grid_2d), len(x_tail_2d)), dtype=np.float64)
        p_true_2d = np.zeros_like(p_pred_2d)
        for i_a, al_v in enumerate(alpha_grid_2d):
            tc_i = {**case_fig, "alpha": float(al_v)}
            phi_i = make_test_phi(tc_i, num_sensors, sensor_hw, device)
            pr_i, _ = predict_on_grid(models["SP-Levy-DeepONet"], phi_i, x_tail_2d, t_fig, device=device)
            tr_i = analytical_ou_pdf(
                x_tail_2d, t=t_fig, ou_rate=-tc_i["a"], D=tc_i["D"],
                alpha=float(al_v), lambda_jump=tc_i["lam"],
                p0_weights=(1.0,), p0_means=(tc_i["m0"],), p0_stds=(tc_i["s0"],),
            )
            p_pred_2d[i_a] = pr_i
            p_true_2d[i_a] = tr_i
        slice_alphas = np.array([1.35, 1.50, 1.75, 1.92], dtype=np.float64)
        p_pred_slices = np.zeros((len(slice_alphas), len(x_tail_2d)), dtype=np.float64)
        p_true_slices = np.zeros_like(p_pred_slices)
        for i_s, al_s in enumerate(slice_alphas):
            tc_s = {**case_fig, "alpha": float(al_s)}
            phi_s = make_test_phi(tc_s, num_sensors, sensor_hw, device)
            pr_s, _ = predict_on_grid(models["SP-Levy-DeepONet"], phi_s, x_tail_2d, t_fig, device=device)
            tr_s = analytical_ou_pdf(
                x_tail_2d, t=t_fig, ou_rate=-tc_s["a"], D=tc_s["D"],
                alpha=float(al_s), lambda_jump=tc_s["lam"],
                p0_weights=(1.0,), p0_means=(tc_s["m0"],), p0_stds=(tc_s["s0"],),
            )
            p_pred_slices[i_s] = pr_s
            p_true_slices[i_s] = tr_s
        np.savez_compressed(
            fig3_cache_path,
            schema_version=np.array(3),
            x_tail_2d=x_tail_2d,
            alpha_grid_2d=alpha_grid_2d,
            p_pred_2d=p_pred_2d,
            p_true_2d=p_true_2d,
            slice_alphas=slice_alphas,
            p_pred_slices=p_pred_slices,
            p_true_slices=p_true_slices,
        )

    ver_summary = json.loads((ROOT / "results" / "revision" / "verifications_summary.json").read_text(encoding="utf-8"))

    fig, _dummy_ax, pal = fig_utils.make_paper_figure(
        nrows=1, ncols=1, aspect=0.71, style_fn=pub_style.apply_pub_style
    )
    fig.clf()
    fig.set_layout_engine(None)
    fig.set_size_inches(fig_utils.PAPER_WIDTH_IN, fig_utils.PAPER_WIDTH_IN * 0.71)

    gs_outer = GridSpec(2, 2, figure=fig, left=0.082, right=0.985, top=0.865, bottom=0.090, wspace=0.28, hspace=0.35)

    def _split_cell_3(spec, hr: tuple[float, float] = (2.05, 1.00), hs: float = 0.10, share_x: bool = True):
        gs_c = GridSpecFromSubplotSpec(2, 1, subplot_spec=spec, height_ratios=list(hr), hspace=hs)
        at = fig.add_subplot(gs_c[0])
        ab = fig.add_subplot(gs_c[1], sharex=at if share_x else None)
        if share_x:
            at.tick_params(labelbottom=False)
        at.tick_params(colors="#000000", labelsize=6.5)
        ab.tick_params(colors="#000000", labelsize=6.5)
        for ax_i in (at, ab):
            ax_i.xaxis.label.set_size(7.4)
            ax_i.yaxis.label.set_size(7.4)
            ax_i.title.set_size(7.9)
            ax_i.title.set_color("#000000")
        return at, ab

    ax_a, ax_a_r = _split_cell_3(gs_outer[0, 0], hr=(2.05, 1.00), hs=0.09, share_x=True)
    ax_b, ax_b_r = _split_cell_3(gs_outer[0, 1], hr=(2.05, 1.00), hs=0.09, share_x=True)
    ax_c, ax_c_r = _split_cell_3(gs_outer[1, 0], hr=(2.05, 1.00), hs=0.09, share_x=True)
    ax_d_top, ax_d_bot = _split_cell_3(gs_outer[1, 1], hr=(1.70, 1.00), hs=0.58, share_x=False)

    # --- Panel (a): Core Density + Pointwise Core Residual ---
    fig_utils.mark_box_cutoff(ax_a, x_cut=4.0, x_limit=5.5)
    fig_utils.plot_method_curve(ax_a, x_eval, p_true_fig, "Reference", label="Exact Fourier", scale="linear")
    for name in plot_order:
        if name in preds_fig:
            fig_utils.plot_method_curve(ax_a, x_eval, preds_fig[name], name, label=name, scale="linear")
    ax_a.set_xlim(-5.5, 5.5)
    ax_a.set_ylim(-0.02, 0.94)
    ax_a.set_yticks([0.0, 0.4, 0.8])
    ax_a.set_ylabel(r"Density $p(x, 1.5)$")
    ax_a.set_title(r"Core density ($\alpha=1.5, t=1.5$)", pad=5, color=pal["black"])
    fig_utils.add_callout(
        ax_a, "Box wall\n($|x|=4$)", xy=(-4.0, 0.21), xytext=(-5.25, 0.48),
        arrow=True, fontsize=5.3, bold=False, ha="left", rad=0.10, box_alpha=0.0,
    )
    fig_utils.add_callout(
        ax_a, "Sub-Gaussian\nbroadening", xy=(1.8, 0.14), xytext=(2.05, 0.56),
        arrow=True, fontsize=5.3, bold=False, ha="left", rad=-0.10, box_alpha=0.0,
    )
    fig_utils.add_panel_tag(ax_a, tag="(a)", x=-0.16, y=1.13)

    ax_a_r.axvline(-4.0, color="#64748B", ls="--", lw=0.70, alpha=0.65, zorder=1)
    ax_a_r.axvline(4.0, color="#64748B", ls="--", lw=0.70, alpha=0.65, zorder=1)
    ax_a_r.axhline(0.0, color="#000000", ls=":", lw=0.75, zorder=2)
    for name in ["Box-Truncated-Log", "Transition-CNF", "Adaptive-t-Flow", "Levy-Score-Operator", "SP-Levy-DeepONet"]:
        if name in preds_fig:
            fig_utils.plot_method_curve(ax_a_r, x_eval, preds_fig[name] - p_true_fig, name, scale="linear")
    ax_a_r.set_ylim(-0.36, 0.28)
    ax_a_r.set_yticks([-0.2, 0.0, 0.2])
    ax_a_r.set_xticks([-4, -2, 0, 2, 4])
    ax_a_r.set_xlabel(r"State $x$")
    ax_a_r.set_ylabel(r"$\Delta p$")

    # --- Panel (b): Whole-Space Semi-Log Tails + Local Tail Exponent kappa_loc ---
    fig_utils.shade_tail_band(ax_b, y_low=1e-6, y_high=1e-2)
    ax_b.axvline(-4.0, color="#64748B", ls="--", lw=0.70, alpha=0.65, zorder=1)
    ax_b.plot([4.0, 4.0], [1e-6, 2.5e-2], color="#64748B", ls="--", lw=0.70, alpha=0.65, zorder=1)
    fig_utils.plot_method_curve(
        ax_b, x_eval, np.maximum(p_true_fig, 1e-10), "Reference", label="Exact Fourier", scale="semilogy", y_floor=1e-10
    )
    for name in plot_order:
        if name in preds_fig:
            fig_utils.plot_method_curve(
                ax_b, x_eval, preds_fig[name], name, label=name, scale="semilogy", y_floor=1e-9
            )
    ax_b.set_xlim(-12.0, 12.0)
    ax_b.set_ylim(1e-6, 12.0)
    ax_b.yaxis.set_major_locator(mticker.FixedLocator([1e-6, 1e-4, 1e-2, 1e0]))
    ax_b.yaxis.set_minor_locator(mticker.NullLocator())
    ax_b.set_ylabel(r"$p(x, 1.5)$ (log)")
    ax_b.set_title(r"Heavy-tail asymptotics ($|x|^{-2.5}$)", pad=5, color=pal["black"])
    fig_utils.add_callout(
        ax_b, "Wrong slope", xy=(-9.2, 1.9e-3), xytext=(-11.5, 0.28),
        arrow=True, fontsize=5.3, bold=False, ha="left", rad=0.08, box_alpha=0.0,
    )
    fig_utils.add_callout(
        ax_b, "Gaussian plunge", xy=(-7.1, 1.6e-5), xytext=(-11.5, 3.0e-6),
        arrow=True, fontsize=5.2, bold=False, ha="left", rad=-0.05, box_alpha=0.0,
    )
    fig_utils.add_callout(
        ax_b, r"Exact $|x|^{-2.5}$", xy=(8.2, 2.3e-4), xytext=(11.4, 3.2e-6),
        arrow=True, fontsize=5.3, bold=False, ha="right", rad=-0.08, box_alpha=0.0,
    )
    fig_utils.add_panel_tag(ax_b, tag="(b)", x=-0.16, y=1.13)

    def _local_kappa(p_arr: np.ndarray) -> np.ndarray:
        abs_x = np.abs(x_eval)
        lp = np.log(np.maximum(p_arr, 1e-18))
        d_lp = np.gradient(lp, x_eval)
        k_arr = -np.sign(x_eval) * abs_x * d_lp - 1.0
        return np.where((abs_x >= 3.5) & (p_arr > 1e-14) & (k_arr >= 0.0) & (k_arr <= 4.35), k_arr, np.nan)

    ax_b_r.axhline(1.5, color="#000000", ls=":", lw=0.85, zorder=2)
    seed_kappas = np.stack([_local_kappa(ps) for ps in sp_seed_preds], axis=0)
    k_lo = np.min(seed_kappas, axis=0)
    k_hi = np.max(seed_kappas, axis=0)
    ax_b_r.fill_between(x_eval, k_lo, k_hi, color="#0072B2", alpha=0.20, lw=0, zorder=5)
    for name in ["Transition-CNF", "Fractional-KRnet", "Adaptive-t-Flow", "Levy-Score-Operator", "SP-Levy-DeepONet"]:
        if name in preds_fig:
            fig_utils.plot_method_curve(ax_b_r, x_eval, _local_kappa(preds_fig[name]), name, scale="linear")
    ax_b_r.set_ylim(0.2, 4.4)
    ax_b_r.set_yticks([1.5, 3.0])
    ax_b_r.set_yticklabels(["1.5", "3.0"])
    ax_b_r.set_xticks([-10, -5, 0, 5, 10])
    ax_b_r.set_xlabel(r"State $x$ (3-seed band)")
    ax_b_r.set_ylabel(r"$\kappa_{\mathrm{loc}}(x)$")
    ax_b_r.text(0.0, 3.45, "3-seed spread", fontsize=5.0, color="#000000", ha="center", va="center")

    # --- Panel (c): Parametric (alpha, |x|) Continuum Phase Map (Exact Single Label Per Level) ---
    log_pred_2d = np.log10(np.maximum(p_pred_2d, 1e-8))
    log_true_2d = np.log10(np.maximum(p_true_2d, 1e-8))
    cf_levels = np.linspace(-5.5, -2.0, 17)
    cf_c3 = ax_c.contourf(
        x_tail_2d, alpha_grid_2d, np.clip(log_pred_2d, -5.5, -2.0),
        levels=cf_levels, cmap="YlGnBu_r", extend="both", alpha=0.88, zorder=0,
    )
    lvl_c3 = [-4.0, -3.2, -2.5]
    cs_exact = ax_c.contour(
        x_tail_2d, alpha_grid_2d, log_true_2d,
        levels=lvl_c3, colors="#000000", linestyles=":", linewidths=0.95, zorder=3,
    )
    manual_c3 = [
        fig_utils.interp_contour_x(x_tail_2d, alpha_grid_2d, log_true_2d, -4.0, 1.62),
        fig_utils.interp_contour_x(x_tail_2d, alpha_grid_2d, log_true_2d, -3.2, 1.62),
        fig_utils.interp_contour_x(x_tail_2d, alpha_grid_2d, log_true_2d, -2.5, 1.62),
    ]
    txt_c3 = ax_c.clabel(
        cs_exact,
        fmt={-4.0: r"$10^{-4}$", -3.2: r"$10^{-3.2}$", -2.5: r"$10^{-2.5}$"},
        fontsize=5.0,
        colors="#000000",
        inline_spacing=2.0,
        manual=manual_c3,
    )
    fig_utils.upright_clabels(txt_c3)
    for t_c in txt_c3:
        t_c.set_rotation(0.0)
        t_c.set_path_effects([pe.Stroke(linewidth=1.8, foreground="white"), pe.Normal()])
    fig_utils.add_inset_colorbar(
        fig,
        ax_c,
        cf_c3,
        bounds=(0.64, 0.81, 0.31, 0.046),
        bg_bounds=(0.60, 0.74, 0.37, 0.21),
        ticks=[-5.2, -3.6, -2.0],
        tick_labels=["-5.2", "-3.6", "-2.0"],
        title=r"$\log_{10}\hat{p}$",
        fontsize=4.8,
    )

    slice_specs = [
        (0, 1.35, "#882255", "-", r"$\alpha=1.35$"),
        (1, 1.50, "#0072B2", "-", r"$\alpha=1.50$"),
        (2, 1.75, "#009E73", "-.", r"$\alpha=1.75$"),
        (3, 1.92, "#57606A", "--", r"$\alpha=1.92$"),
    ]
    for i_s, al_v, col_s, ls_s, lbl_s in slice_specs:
        ax_c.axhline(al_v, color=col_s, ls=ls_s, lw=1.05, alpha=0.90, zorder=4)
        mask_v = p_true_slices[i_s] >= 1e-7
        dlog_s = np.log10(np.maximum(p_pred_slices[i_s], 1e-9)) - np.log10(np.maximum(p_true_slices[i_s], 1e-9))
        (l_sl,) = ax_c_r.plot(x_tail_2d, np.where(mask_v, dlog_s, np.nan), color=col_s, ls=ls_s, lw=1.40, label=lbl_s, zorder=5)
        if abs(al_v - 1.50) < 1e-3:
            l_sl.set_path_effects([pe.Stroke(linewidth=2.2, foreground="white"), pe.Normal()])

    ax_c.set_xlim(2.6, 12.0)
    ax_c.set_ylim(1.32, 1.94)
    ax_c.set_yticks([1.35, 1.50, 1.75, 1.92])
    ax_c.set_ylabel(r"Stability index $\alpha$")
    ax_c.set_title(r"Parametric $\log_{10} p$ (dotted: Fourier)", pad=5, color=pal["black"])
    fig_utils.add_panel_tag(ax_c, tag="(c)", x=-0.16, y=1.13)

    ax_c_r.axhline(0.0, color="#000000", ls=":", lw=0.75, zorder=2)
    ax_c_r.set_xticks([3, 6, 9, 12])
    ax_c_r.set_ylim(-0.20, 0.27)
    ax_c_r.set_yticks([-0.15, 0.0, 0.15])
    ax_c_r.set_xlabel(r"Tail radius $|x|$")
    ax_c_r.set_ylabel(r"$\Delta \log_{10} p$")
    ax_c_r.legend(loc="upper center", ncol=4, frameon=False, fontsize=4.6, handlelength=1.0, handletextpad=0.20, columnspacing=0.45, borderpad=0.08)

    # --- Panel (d): 24 Unseen OOD Regimes (Top) + Remark 1 Heavy-IC Adaptation (Bottom) ---
    ood_data = ver_summary["part4_generalization_seeds_latency"]["unseen_24_cases"]
    ood_specs = [
        ("SP-Levy-DeepONet", "SP-Levy", (0.025, 0.30, "left")),
        ("Adaptive-t-Flow", "Adapt.-t", (0.048, 7.0, "center")),
        ("SMM-Operator", "SMM", (0.045, 220.0, "right")),
        ("Levy-Score-Operator", "Levy-Sc.", (0.118, 22.0, "left")),
        ("Fractional-KRnet", "F-KRnet", (0.135, 1150.0, "left")),
        ("Transition-CNF", "T-CNF", (0.280, 1750.0, "right")),
        ("PAPS-GMD", "PAPS", (0.370, 8200.0, "right")),
    ]
    for m_k, short_m, (tx_o, ty_o, ha_o) in ood_specs:
        r_o = ood_data[m_k]
        tv_v = float(r_o["tv_dist"])
        tl_v = float(r_o["tail_rel_l2"])
        st_o = fig_utils.get_style(m_k)
        mk_o = fig_utils.METHOD_MARKERS.get(m_k, "o")
        ms_o = 5.6 if m_k == "SP-Levy-DeepONet" else 4.2
        ax_d_top.loglog([tv_v], [tl_v], marker=mk_o, color=st_o["color"], mec="#000000", mew=0.48, ms=ms_o, ls="none", zorder=st_o["z"] + 2)
        ax_d_top.text(tx_o, ty_o, short_m, fontsize=4.9, color="#000000", ha=ha_o, va="center", zorder=11)

    ax_d_top.set_xlim(0.016, 0.65)
    ax_d_top.set_ylim(0.08, 2.2e4)
    ax_d_top.set_xticks([0.02, 0.06, 0.2, 0.5])
    ax_d_top.set_xticklabels(["0.02", "0.06", "0.2", "0.5"])
    ax_d_top.set_yticks([1e-1, 1e1, 1e3])
    ax_d_top.xaxis.set_minor_locator(mticker.NullLocator())
    ax_d_top.yaxis.set_minor_locator(mticker.NullLocator())
    ax_d_top.set_xlabel("Held-Out Core TV")
    ax_d_top.set_ylabel(r"Held-Out Rel-$L^2$", fontsize=7.6)
    ax_d_top.set_title("24-Case Held-Out & Remark 1 IC Test", pad=5, color=pal["black"])
    ax_d_top.grid(True, which="major", alpha=0.14, lw=0.4)
    fig_utils.add_panel_tag(ax_d_top, tag="(d)", x=-0.20, y=1.14)

    hic = ver_summary["part2_heavy_ic"]
    fixed_ic = hic["Fixed-CKM (kappa=alpha)"]
    aware_ic = hic["Initial-Aware (kappa=min(beta0,alpha))"]
    metric_keys = [
        ("tail_rel_l2", r"Tail $L^2$"),
        ("tail_exp_err", r"$|\hat{\kappa}-\kappa|$"),
        ("wasserstein_1", r"$W_1$"),
    ]
    y_pos = np.array([2.0, 1.0, 0.0], dtype=float)
    for idx_m, (mk_h, lbl_h) in enumerate(metric_keys):
        v_fix = float(fixed_ic[mk_h])
        v_awa = float(aware_ic[mk_h])
        yy = y_pos[idx_m]
        ax_d_bot.plot([v_awa, v_fix], [yy, yy], color="#64748B", lw=1.10, zorder=3)
        ax_d_bot.plot([v_fix], [yy], "s", color="#D55E00", mfc="white", mew=1.0, ms=4.2, zorder=6)
        ax_d_bot.plot([v_awa], [yy], "o", color="#0072B2", mec="#000000", mew=0.45, ms=4.5, zorder=7)
        ratio_h = v_fix / max(v_awa, 1e-12)
        ax_d_bot.text(v_fix + 0.03, yy, f"{ratio_h:.1f}" + r"$\times$", fontsize=4.9, color="#000000", ha="left", va="center")

    h_d_bot = [
        Line2D([0], [0], marker="s", color="#D55E00", mfc="white", mew=0.95, ms=4.0, ls="none", label=r"Fixed $\kappa=\alpha$"),
        Line2D([0], [0], marker="o", color="#0072B2", mec="#000000", mew=0.45, ms=4.2, ls="none", label=r"Aware $\kappa_{\mathrm{eff}}=1.2$"),
    ]
    ax_d_bot.legend(handles=h_d_bot, loc="lower right", frameon=False, fontsize=4.8, handletextpad=0.22, labelspacing=0.16, borderpad=0.10)
    ax_d_bot.set_xlim(0.0, 0.92)
    ax_d_bot.set_ylim(-0.5, 2.5)
    ax_d_bot.set_yticks(y_pos)
    ax_d_bot.set_yticklabels([lbl_h for _, lbl_h in metric_keys])
    ax_d_bot.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_d_bot.set_xlabel(r"Remark 1 error ($\beta_0=1.2 < \alpha=1.6$)")

    for ax_s in (ax_a, ax_a_r, ax_b, ax_b_r, ax_c, ax_c_r, ax_d_top, ax_d_bot):
        ax_s.spines["top"].set_visible(False)
        ax_s.spines["right"].set_visible(False)

    handles, labels = ax_a.get_legend_handles_labels()
    fig_utils.add_top_legend(fig, handles, labels, ncol=5, y=0.988, fontsize=6.1)

    pub_style.save_pub_figure(fig, str(out_dir / "fig3_benchmark0_ou_tails"))
    plt.close(fig)

    print("\n=== Benchmark 0 (1D Alpha-Stable OU) Summary ===")
    for r in summary_rows:
        print(
            f"{r['model']:22s} | MassViol={r['mass_violation']:.2e} | Neg%={100*r['negativity_rate']:.2f}% "
            f"| TV={r['tv_dist']:.4f} | KL={r['kl_div']:.4f} | TailRelL2={r['tail_rel_l2']:.4f} "
            f"| TailExpErr={r['tail_exp_err']:.3f}"
        )


if __name__ == "__main__":
    main()
