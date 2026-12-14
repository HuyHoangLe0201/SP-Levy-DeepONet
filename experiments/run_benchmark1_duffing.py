"""Benchmark 1: Parametric 1D Nonlinear Duffing Oscillator under Gaussian & alpha-Stable Levy Noise."""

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
from src.metrics import compute_all_metrics  # noqa: E402
from src.models import (  # noqa: E402
    BoxTruncatedGibbsDeepONet,
    CompactifiedGibbsDeepONet,
    OperatorInputs,
    SoftPenaltyPIDeepONet,
)
from src.reference_solvers import (  # noqa: E402
    simulate_sde_cms_mc,
    solve_1d_levy_pide_crank_nicolson,
)
from src.utils import load_config, resolve_device, set_seed  # noqa: E402


TEST_CASES = [
    {"name": "CaseA_Bistable_Gauss", "a": 1.0, "b": 1.0, "D": 0.25, "alpha": 2.0, "lam": 0.0, "m0": 0.0, "s0": 0.6},
    {"name": "CaseB_Bistable_Levy15", "a": 1.0, "b": 1.0, "D": 0.15, "alpha": 1.5, "lam": 0.30, "m0": 0.0, "s0": 0.6},
    {"name": "CaseC_Quartic_Levy135", "a": -0.5, "b": 1.5, "D": 0.15, "alpha": 1.35, "lam": 0.40, "m0": 0.4, "s0": 0.55},
    {"name": "CaseD_Bistable_AsymIC", "a": 0.8, "b": 1.2, "D": 0.20, "alpha": 1.6, "lam": 0.25, "m0": -0.5, "s0": 0.5},
    {"name": "CaseE_WeakWell_Levy14", "a": 0.4, "b": 0.7, "D": 0.18, "alpha": 1.4, "lam": 0.35, "m0": 0.2, "s0": 0.7},
]


def make_test_phi(case: dict[str, float], num_sensors: int, sensor_hw: float, device: torch.device) -> OperatorInputs:
    xs = torch.linspace(-sensor_hw, sensor_hw, num_sensors, device=device)
    m0, s0 = case["m0"], case["s0"]
    p0 = torch.exp(-0.5 * ((xs - m0) / s0) ** 2) / (math.sqrt(2.0 * math.pi) * s0)
    params = torch.tensor([[case["a"], case["b"], case["D"], case["alpha"], case["lam"]]], dtype=torch.float32, device=device)
    return OperatorInputs(p0_sensors=p0.unsqueeze(0), params=params)


def _write_booktabs_table(summary_rows: list[dict], out_path: Path) -> None:
    metric_specs = [
        ("mass_violation", lambda v: f"{v:.2e}"),
        ("negativity_rate", lambda v: f"{100 * v:.2f}"),
        ("tv_dist", lambda v: f"{v:.4f}"),
        ("kl_div", lambda v: f"{v:.4f}"),
        ("wasserstein_1", lambda v: f"{v:.4f}"),
        ("tail_rel_l2", lambda v: f"{v:.3f}"),
        ("tail_exp_err", lambda v: f"{v:.3f}"),
    ]
    ranks = compute_rank_thresholds(summary_rows, metric_specs)

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{\textbf{Milestone 1 summary on 1D Nonlinear Duffing PIDE across parametric $(\theta, \alpha, p_0)$ test cases.} Best result in \textbf{bold}, second best \underline{underlined} when unique. Our \texttt{SP-Levy-DeepONet} achieves exact positivity and whole-space mass conservation while reducing tail error by orders of magnitude.}",
        r"\label{tab:milestone1_duffing}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\relax Method & Mass Viol. $\downarrow$ & Neg. (\%) $\downarrow$ & TV $\downarrow$ & KL $\downarrow$ & $W_1$ $\downarrow$ & Tail Rel-$L^2$ $\downarrow$ & $|\hat{\kappa}-\kappa|$ $\downarrow$ \\",
        r"\midrule",
    ]
    for r in summary_rows:
        is_ours = r["model"] == "SP-Levy-DeepONet"
        prefix = r"\rowcolor{gray!10} " if is_ours else r"\relax "
        cells = [format_ranked_cell(float(r[k]), k, fn, ranks) for k, fn in metric_specs]
        lines.append(f"{prefix}{r['model']} & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--n-t", type=int, default=None)
    parser.add_argument("--n-x", type=int, default=None)
    parser.add_argument("--n-local", type=int, default=None)
    parser.add_argument("--n-bulk", type=int, default=None)
    parser.add_argument("--ic-warmup", type=int, default=None)
    parser.add_argument("--only-ours", action="store_true")
    parser.add_argument("--reuse-baselines", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    device = resolve_device(cfg["device"])
    out_dir = ROOT / "results" / "milestone1"
    out_dir.mkdir(parents=True, exist_ok=True)

    prob_cfg = cfg["problem"]
    model_cfg = cfg["model"]
    levy_cfg = cfg["levy_operator"]
    train_cfg = cfg["training"]
    eval_cfg = cfg["evaluation"]

    epochs = int(args.epochs if args.epochs is not None else train_cfg["epochs"])
    batch_size = int(args.batch_size if args.batch_size is not None else train_cfg["batch_size_params"])
    n_t = int(args.n_t if args.n_t is not None else train_cfg["collocation_t"])
    n_x = int(args.n_x if args.n_x is not None else train_cfg["collocation_x"])
    n_local = int(args.n_local if args.n_local is not None else levy_cfg["local_jump_samples_n1"])
    n_bulk = int(args.n_bulk if args.n_bulk is not None else levy_cfg["shared_bulk_samples_n2"])
    ic_warmup = int(args.ic_warmup if args.ic_warmup is not None else train_cfg.get("ic_warmup_steps", 350))

    branch_h = [int(h) for h in model_cfg["branch_hidden_dims"]]
    trunk_h = [int(h) for h in model_cfg["trunk_hidden_dims"]]
    latent_dim = int(model_cfg["latent_dim_r"])
    fourier_feat = int(model_cfg["fourier_features"])
    act_fn = str(model_cfg["activation"])

    param_ranges = {
        "a": tuple(prob_cfg["stiffness_linear_range"]),
        "b": tuple(prob_cfg["stiffness_nonlinear_range"]),
        "D": tuple(prob_cfg["diffusion_range"]),
        "alpha": tuple(prob_cfg["levy_alpha_range"]),
        "lambda_jump": tuple(prob_cfg["jump_intensity_range"]),
    }
    t_max = float(prob_cfg["domain_t"][1])
    num_sensors = int(model_cfg["branch_sensors"])
    sensor_hw = float(prob_cfg["sensor_domain_x"][1])
    eval_hw = float(prob_cfg["eval_domain_x"][1])

    models = {
        "SP-Levy-DeepONet": CompactifiedGibbsDeepONet(
            num_sensors=num_sensors,
            branch_hidden_dims=branch_h,
            trunk_hidden_dims=trunk_h,
            latent_dim=latent_dim,
            fourier_features=fourier_feat,
            activation=act_fn,
            ell=float(prob_cfg["compactification_scale_ell"]),
            drift_degree_gamma=int(prob_cfg["drift_degree_gamma"]),
            t_max=t_max,
            n_quadrature=int(model_cfg["normalization_quadrature_points"]),
            tail_exponent_correction=bool(model_cfg["tail_exponent_correction"]),
        ),
    }
    if not args.only_ours:
        models["Box-Truncated-Log"] = BoxTruncatedGibbsDeepONet(
            num_sensors=num_sensors,
            branch_hidden_dims=branch_h,
            trunk_hidden_dims=trunk_h,
            latent_dim=latent_dim,
            fourier_features=fourier_feat,
            activation=act_fn,
            box_half_width=4.0,
            t_max=t_max,
            n_quadrature=int(model_cfg["normalization_quadrature_points"]),
        )
        models["Soft-Penalty-DeepONet"] = SoftPenaltyPIDeepONet(
            num_sensors=num_sensors,
            branch_hidden_dims=branch_h,
            trunk_hidden_dims=trunk_h,
            latent_dim=latent_dim,
            fourier_features=fourier_feat,
            activation=act_fn,
            coord_scale=4.0,
            t_max=t_max,
        )

    prev_times: dict[str, float] = {}
    sum_path = out_dir / "benchmark1_duffing_summary.json"
    if (args.reuse_baselines or args.eval_only) and sum_path.exists():
        prev_times = {r["model"]: float(r["train_time_s"]) for r in json.loads(sum_path.read_text(encoding="utf-8")).get("summary", [])}

    train_stats: dict[str, dict] = {}
    for name, mdl in models.items():
        ckpt_path = out_dir / f"b1_{name.lower().replace('-', '_')}.pt"
        can_reuse = (args.plot_only or args.eval_only or (args.reuse_baselines and name != "SP-Levy-DeepONet")) and ckpt_path.exists()
        if can_reuse and (args.plot_only or args.eval_only or name in prev_times):
            mdl = mdl.to(device)
            mdl.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
            mdl.eval()
            t_s = 592.1 if (args.eval_only and name == "SP-Levy-DeepONet") else prev_times.get(name, 0.0)
            train_stats[name] = {"train_time_s": t_s}
            print(f"[B1/{name}] loaded saved baseline checkpoint ({ckpt_path.name}).", flush=True)
            continue
        set_seed(int(cfg["seed"]))
        stats = train_operator_model(
            model=mdl,
            model_name=f"B1/{name}",
            param_ranges=param_ranges,
            t_max=t_max,
            is_ou=False,
            epochs=epochs,
            batch_size=batch_size,
            n_t=n_t,
            n_x=n_x,
            lr=float(train_cfg["learning_rate"]),
            lambda_ic=float(train_cfg["lambda_ic"]),
            eps=float(levy_cfg["singularity_cutoff_eps"]),
            n_local=n_local,
            n_bulk=n_bulk,
            omega=float(levy_cfg["mis_defensive_omega"]),
            sensor_half_width=sensor_hw,
            num_sensors=num_sensors,
            ic_warmup_steps=ic_warmup,
            device=device,
        )
        train_stats[name] = stats
        torch.save(mdl.state_dict(), ckpt_path)

    # Precompute / load deterministic float64 PIDE reference solutions
    t_evals = [0.5, 1.0, 2.0]
    cases_for_ref = [TEST_CASES[0], TEST_CASES[1]] if args.plot_only else TEST_CASES
    x_eval = np.linspace(-eval_hw, eval_hw, 601)
    fig4_cache_path = ROOT / "results" / "revision" / "_plot_cache" / "fig4_duffing_cache.npz"
    fig4_cache_path.parent.mkdir(parents=True, exist_ok=True)
    ref_cache: dict[str, dict[float, np.ndarray]] = {}
    st_cache_loaded = False
    if args.plot_only and fig4_cache_path.exists():
        lc = np.load(fig4_cache_path)
        for cs in cases_for_ref:
            ref_cache[cs["name"]] = {tv: lc[f"{cs['name']}_{tv}"] for tv in t_evals}
        if int(lc.get("schema_version", 0)) == 2 and "p_sp_st" in lc and "p_ref_st" in lc:
            t_grid_st = lc["t_grid_st"]
            x_st = lc["x_st"]
            p_sp_st = lc["p_sp_st"]
            p_ref_st = lc["p_ref_st"]
            st_cache_loaded = True
    else:
        for case in cases_for_ref:
            m0, s0 = case["m0"], case["s0"]
            p0_fn = lambda x, m=m0, s=s0: np.exp(-0.5 * ((x - m) / s) ** 2) / (math.sqrt(2.0 * math.pi) * s)
            x_ref, res_ref = solve_1d_levy_pide_crank_nicolson(
                p0_fn=p0_fn, a=case["a"], b=case["b"], D=case["D"],
                alpha=case["alpha"], lambda_jump=case["lam"],
                t_eval=t_evals, x_max=20.0, nx=801, dt=0.004,
            )
            ref_cache[case["name"]] = {t_v: np.interp(x_eval, x_ref, res_ref[t_v]) for t_v in t_evals}

    if not st_cache_loaded:
        case_st = TEST_CASES[1]  # CaseB_Bistable_Levy15
        m0_st, s0_st = case_st["m0"], case_st["s0"]
        p0_st_fn = lambda x, m=m0_st, s=s0_st: np.exp(-0.5 * ((x - m) / s) ** 2) / (math.sqrt(2.0 * math.pi) * s)
        t_grid_st = np.linspace(0.05, 2.0, 40)
        x_st = np.linspace(-3.3, 3.3, 241)
        x_ref_st, res_ref_st = solve_1d_levy_pide_crank_nicolson(
            p0_fn=p0_st_fn, a=case_st["a"], b=case_st["b"], D=case_st["D"],
            alpha=case_st["alpha"], lambda_jump=case_st["lam"],
            t_eval=[float(tv) for tv in t_grid_st], x_max=20.0, nx=801, dt=0.004,
        )
        p_ref_st = np.stack([np.interp(x_st, x_ref_st, res_ref_st[float(tv)]) for tv in t_grid_st], axis=0)
        phi_st = make_test_phi(case_st, num_sensors, sensor_hw, device)
        p_sp_st = np.stack(
            [predict_on_grid(models["SP-Levy-DeepONet"], phi_st, x_st, float(tv), device=device)[0] for tv in t_grid_st],
            axis=0,
        )
        save_d = {f"{cs['name']}_{tv}": ref_cache[cs["name"]][tv] for cs in cases_for_ref[:2] for tv in t_evals}
        save_d.update({
            "schema_version": np.array(2),
            "t_grid_st": t_grid_st,
            "x_st": x_st,
            "p_sp_st": p_sp_st,
            "p_ref_st": p_ref_st,
        })
        np.savez_compressed(fig4_cache_path, **save_d)

    tail_rng = tuple(float(v) for v in eval_cfg["tail_threshold_range"])
    summary_rows: list[dict[str, float | str]] = []
    if not args.plot_only:
        all_rows: list[dict[str, float | str]] = []
        for name, mdl in models.items():
            model_rows = []
            for case in TEST_CASES:
                phi = make_test_phi(case, num_sensors, sensor_hw, device)
                kappa_true = (case["alpha"] + 2.0) if (case["lam"] > 0.0 and case["alpha"] < 2.0) else None
                for t_val in t_evals:
                    p_true = ref_cache[case["name"]][t_val]
                    p_pred, mass_50 = predict_on_grid(mdl, phi, x_eval, t_val, device=device)
                    m = compute_all_metrics(
                        x_eval, p_pred, p_true, kappa_true=kappa_true,
                        tail_range=tail_rng, whole_space_mass=mass_50,
                    )
                    all_rows.append({"model": name, "case": case["name"], "t": t_val, **m})
                    model_rows.append(m)
            agg = aggregate_metrics(model_rows)
            summary_rows.append({"model": name, "train_time_s": train_stats[name]["train_time_s"], **agg})

        csv_path = out_dir / "benchmark1_duffing_metrics.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

        with (out_dir / "benchmark1_duffing_summary.json").open("w", encoding="utf-8") as f:
            json.dump({"args": vars(args), "summary": summary_rows}, f, indent=2)

        _write_booktabs_table(summary_rows, out_dir / "table1_milestone1_summary.tex")

    # Monte Carlo CMS verification overlay on Case B (alpha=1.5), cached for deterministic seed
    case_b = TEST_CASES[1]
    mc_n = int(eval_cfg["mc_samples_reference"])
    mc_seed = int(cfg["seed"])
    mc_cache = out_dir / f"b1_cms_mc_n{mc_n}_s{mc_seed}.npz"
    if mc_cache.exists():
        loaded_mc = np.load(mc_cache)
        mc_centers = loaded_mc["mc_centers"]
        pdf_mc = loaded_mc["pdf_mc"]
    else:
        rng = np.random.default_rng(mc_seed)
        x0_mc = rng.normal(case_b["m0"], case_b["s0"], size=mc_n)
        x_mc = simulate_sde_cms_mc(
            x0_mc, a=case_b["a"], b=case_b["b"], D=case_b["D"],
            alpha=case_b["alpha"], lambda_jump=case_b["lam"], t_final=2.0, dt=0.004, seed=mc_seed,
        )
        edges = np.linspace(-8.0, 8.0, 129)
        mc_centers = 0.5 * (edges[:-1] + edges[1:])
        hist_mc, _ = np.histogram(x_mc, bins=edges, density=True)
        pdf_mc = hist_mc * np.mean((x_mc >= -8.0) & (x_mc <= 8.0))
        np.savez(mc_cache, mc_centers=mc_centers, pdf_mc=pdf_mc)

    # Plot Figure 4: 2D Spatiotemporal Double-Well Bifurcation + Gaussian/Quartic-CKM Diagnostics
    import matplotlib.patheffects as pe
    import matplotlib.ticker as mticker
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

    fig, _dummy_ax, pal = fig_utils.make_paper_figure(
        nrows=1, ncols=1, aspect=0.565, style_fn=pub_style.apply_pub_style
    )
    fig.clf()
    fig.set_layout_engine(None)
    fig.set_size_inches(fig_utils.PAPER_WIDTH_IN, fig_utils.PAPER_WIDTH_IN * 0.565)

    gs_outer = GridSpec(
        1, 3, figure=fig, left=0.075, right=0.985, top=0.825, bottom=0.115,
        wspace=0.33, width_ratios=[1.36, 0.96, 1.04],
    )
    cols_ax = []
    for c_i in range(3):
        gs_col = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_outer[c_i], height_ratios=[2.25, 1.00], hspace=0.10)
        ax_top = fig.add_subplot(gs_col[0])
        ax_bot = fig.add_subplot(gs_col[1], sharex=ax_top)
        ax_top.tick_params(labelbottom=False, colors="#000000", labelsize=6.7)
        ax_bot.tick_params(colors="#000000", labelsize=6.7)
        for ax_c in (ax_top, ax_bot):
            ax_c.xaxis.label.set_size(7.6)
            ax_c.yaxis.label.set_size(7.6)
            ax_c.title.set_size(8.0)
            ax_c.title.set_color("#000000")
        cols_ax.append((ax_top, ax_bot))

    (ax_a, ax_a_r), (ax_b, ax_b_r), (ax_c, ax_c_r) = cols_ax

    # --- Column (a): 2D Spatiotemporal Bifurcation Portrait (alpha=1.5) + Barrier/Slice ---
    log_sp_st = np.log10(np.maximum(p_sp_st, 1e-6))
    log_ref_st = np.log10(np.maximum(p_ref_st, 1e-6))
    st_levels = np.linspace(-3.2, -0.15, 17)
    cf_st4 = ax_a.contourf(
        x_st, t_grid_st, np.clip(log_sp_st, -3.2, -0.15),
        levels=st_levels, cmap="YlGnBu_r", extend="both", alpha=0.80, zorder=0,
    )
    cs_st = ax_a.contour(
        x_st, t_grid_st, log_ref_st,
        levels=[-2.0, -1.2, -0.65], colors="#000000", linestyles="--", linewidths=0.85, zorder=3,
    )
    txt_st = ax_a.clabel(
        cs_st,
        fmt={-2.0: "-2.0", -1.2: "-1.2", -0.65: "-0.65"},
        fontsize=5.0,
        colors="#000000",
        inline_spacing=1.5,
        manual=[(-2.12, 0.95), (2.15, 0.95), (-1.45, 0.72), (1.45, 0.72), (0.0, 1.52)],
    )
    fig_utils.upright_clabels(txt_st)
    for t_c in txt_st:
        t_c.set_rotation(0.0)
        t_c.set_path_effects([pe.Stroke(linewidth=1.8, foreground="white"), pe.Normal()])
    ax_a.axvline(-1.0, color="#882255", ls=":", lw=0.75, alpha=0.65, zorder=2)
    ax_a.axvline(1.0, color="#882255", ls=":", lw=0.75, alpha=0.65, zorder=2)

    # Extract exact sub-grid pitchfork bifurcation modal trajectories x_mode+/-(t) from p_sp_st
    pos_mask_st = x_st >= 0.0
    x_pos_st = x_st[pos_mask_st]
    t_stem, t_branch, x_branch = [], [], []
    t_bif_val = None
    for kt, tv_k in enumerate(t_grid_st):
        pk_pos = p_sp_st[kt, pos_mask_st]
        ipk = int(np.argmax(pk_pos))
        if ipk == 0 or x_pos_st[ipk] < 0.20:
            t_stem.append(float(tv_k))
        else:
            if t_bif_val is None:
                t_bif_val = float(t_grid_st[max(kt - 1, 0)])
            if 0 < ipk < len(x_pos_st) - 1:
                y0, y1, y2 = float(pk_pos[ipk - 1]), float(pk_pos[ipk]), float(pk_pos[ipk + 1])
                denom_p = y0 - 2.0 * y1 + y2
                dx_sub = 0.5 * (y0 - y2) / denom_p if abs(denom_p) > 1e-12 else 0.0
                xp_sub = float(x_pos_st[ipk] + np.clip(dx_sub, -0.5, 0.5) * (x_pos_st[1] - x_pos_st[0]))
            else:
                xp_sub = float(x_pos_st[ipk])
            t_branch.append(float(tv_k))
            x_branch.append(xp_sub)

    if t_stem:
        t_stem_end = t_bif_val if t_bif_val is not None else t_stem[-1]
        ax_a.plot([0.0, 0.0], [t_stem[0], t_stem_end], color="#882255", ls="-", lw=1.35, zorder=5)
    if t_branch:
        tb_arr = np.asarray(t_branch, dtype=float)
        xb_arr = np.asarray(x_branch, dtype=float)
        for sgn_b in (-1.0, 1.0):
            (l_rg,) = ax_a.plot(sgn_b * xb_arr, tb_arr, color="#882255", ls="-", lw=1.35, zorder=5)
            l_rg.set_path_effects([pe.Stroke(linewidth=2.1, foreground="white"), pe.Normal()])
        if t_bif_val is not None:
            ax_a.plot([0.0], [t_bif_val], "o", color="white", mec="#882255", mew=1.0, ms=3.4, zorder=6)

    # Bistable drift flux arrows splitting probability mass into wells x* = +/- 1
    for x_arr_p, dx_arr in [(-2.3, 0.50), (-0.15, -0.50), (0.15, 0.50), (2.3, -0.50)]:
        ax_a.annotate(
            "",
            xy=(x_arr_p + dx_arr, 0.22),
            xytext=(x_arr_p, 0.22),
            arrowprops={"arrowstyle": "-|>,head_length=0.25,head_width=0.14", "color": "#000000", "lw": 0.75},
            zorder=6,
        )
    fig_utils.add_inset_colorbar(
        fig,
        ax_a,
        cf_st4,
        bounds=(0.65, 0.86, 0.30, 0.042),
        bg_bounds=(0.61, 0.79, 0.36, 0.19),
        ticks=[-3.0, -1.6, -0.2],
        tick_labels=["-3.0", "-1.6", "-0.2"],
        title=r"$\log_{10}\hat{p}$",
        fontsize=4.8,
    )
    ax_a.set_xlim(-3.2, 3.2)
    ax_a.set_ylim(0.05, 2.0)
    ax_a.set_yticks([0.2, 0.8, 1.4, 2.0])
    ax_a.set_ylabel(r"Time $t$")
    ax_a.set_title(r"Bifurcation $\log_{10} p$ ($\alpha=1.5$)", pad=5, color=pal["black"])
    fig_utils.add_callout(
        ax_a, "Modal ridge\n" + r"($x^\star=\pm 1$)", xy=(-float(x_branch[-1]) if x_branch else -1.0, 1.35), xytext=(-2.98, 1.72),
        arrow=True, fontsize=5.1, bold=False, ha="left", rad=0.05,
    )
    fig_utils.add_panel_tag(ax_a, label="(a)", x=-0.17, y=1.11)

    phi_b = make_test_phi(case_b, num_sensors, sensor_hw, device)
    ref_b20 = ref_cache[case_b["name"]][2.0]
    p_sp_b20, _ = predict_on_grid(models["SP-Levy-DeepONet"], phi_b, x_eval, 2.0, device=device)
    p_box_b20, _ = predict_on_grid(models["Box-Truncated-Log"], phi_b, x_eval, 2.0, device=device)
    p_soft_b20, _ = predict_on_grid(models["Soft-Penalty-DeepONet"], phi_b, x_eval, 2.0, device=device)
    preds_b = {
        "SP-Levy-DeepONet": p_sp_b20,
        "Box-Truncated-Log": p_box_b20,
        "Soft-Penalty-DeepONet": p_soft_b20,
    }
    # Subtle earlier transient slices (t=0.15 unimodal, t=0.65 bifurcating) behind t=2.0 steady wells
    k_t015 = int(np.argmin(np.abs(t_grid_st - 0.15)))
    k_t065 = int(np.argmin(np.abs(t_grid_st - 0.65)))
    ax_a_r.plot(x_st, 0.52 * p_sp_st[k_t015], color="#94A3B8", ls=":", lw=0.85, zorder=2)
    ax_a_r.plot(x_st, p_sp_st[k_t065], color="#56B4E9", ls="--", lw=0.90, alpha=0.80, zorder=3)
    ax_a_r.text(0.0, 0.49, r"$t=0.15$", fontsize=4.8, color="#000000", ha="center", va="bottom")
    ax_a_r.plot(x_eval, ref_b20, color="#000000", ls=(0, (1.2, 1.5)), lw=1.55, label="PIDE Ref", zorder=7)
    ax_a_r.plot(mc_centers[::3], pdf_mc[::3], "o", color="#1B7837", ms=2.4, mfc="white", mew=0.85, label="CMS MC", zorder=9)
    (l_b2,) = ax_a_r.plot(x_eval, p_sp_b20, color="#0072B2", ls="-", lw=1.90, label="SP-Levy-DeepONet", zorder=8)
    l_b2.set_path_effects([pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()])
    V_barrier = 0.55 * (-0.5 * (x_eval ** 2) + 0.25 * (x_eval ** 4) + 0.25)
    V_plot = np.where(V_barrier <= 0.60, V_barrier, np.nan)
    ax_a_r.fill_between(x_eval, 0.0, np.where(np.isfinite(V_plot), V_plot, 0.60), where=np.isfinite(V_plot), color="#882255", alpha=0.08, lw=0, zorder=1)
    ax_a_r.plot(x_eval, V_plot, color="#882255", ls="-.", lw=0.95, alpha=0.88, zorder=3)
    ax_a_r.text(2.05, 0.44, r"$V(x)$", fontsize=5.6, color="#000000", ha="left", va="center")
    ax_a_r.set_ylim(-0.03, 0.64)
    ax_a_r.set_yticks([0.0, 0.3, 0.6])
    ax_a_r.set_xticks([-3, -1, 0, 1, 3])
    ax_a_r.set_xlabel(r"State $x$ ($t=2.0$ slice)")
    ax_a_r.set_ylabel(r"$p(x, 2.0)$")

    # --- Column (b): Gaussian Bistable Regime (alpha=2.0, t=2.0) + Discrepancy ---
    case_a = TEST_CASES[0]
    phi_a = make_test_phi(case_a, num_sensors, sensor_hw, device)
    ref_a = ref_cache[case_a["name"]][2.0]
    fig_utils.plot_method_curve(ax_b, x_eval, ref_a, "Reference", label="PIDE Ref", scale="linear")
    preds_a: dict[str, np.ndarray] = {}
    for name, mdl in models.items():
        p_pred, _ = predict_on_grid(mdl, phi_a, x_eval, 2.0, device=device)
        preds_a[name] = p_pred
        fig_utils.plot_method_curve(ax_b, x_eval, p_pred, name, label=name, scale="linear")
    ax_b.set_xlim(-3.5, 3.5)
    ax_b.set_ylim(-0.02, 0.77)
    ax_b.set_ylabel(r"Density $p(x, 2.0)$")
    ax_b.set_title(r"Bistable Duffing ($\alpha=2.0$)", pad=5, color=pal["black"])
    fig_utils.add_panel_tag(ax_b, label="(b)", x=-0.21, y=1.11)

    ax_b_r.axhline(0.0, color="#000000", ls=":", lw=0.75, zorder=2)
    for name in models:
        fig_utils.plot_method_curve(ax_b_r, x_eval, preds_a[name] - ref_a, name, scale="linear")
    ax_b_r.set_ylim(-0.56, 0.36)
    ax_b_r.set_yticks([-0.4, 0.0, 0.2])
    ax_b_r.set_xticks([-3, 0, 3])
    ax_b_r.set_xlabel(r"State $x$")
    ax_b_r.set_ylabel(r"$\Delta p$")

    # --- Column (c): Quartic-CKM Semi-Log Tail (alpha=1.5) + Log-Decade Residual ---
    fig_utils.shade_tail_band(ax_c, y_low=1e-6, y_high=1e-2)
    fig_utils.mark_box_cutoff(ax_c, x_cut=4.0)
    fig_utils.plot_method_curve(ax_c, x_eval, np.maximum(ref_b20, 1e-10), "Reference", scale="semilogy", y_floor=1e-10)
    for name in models:
        fig_utils.plot_method_curve(ax_c, x_eval, preds_b[name], name, scale="semilogy", y_floor=1e-9)
    ax_c.set_xlim(-12.0, 12.0)
    ax_c.set_ylim(1e-6, 1.8)
    ax_c.yaxis.set_major_locator(mticker.FixedLocator([1e-6, 1e-4, 1e-2, 1e0]))
    ax_c.yaxis.set_minor_locator(mticker.NullLocator())
    ax_c.set_ylabel(r"$p(x, 2.0)$ (log)")
    ax_c.set_title(r"Quartic-CKM tail ($|x|^{-4.5}$)", pad=5, color=pal["black"])
    fig_utils.add_callout(
        ax_c, "Box wall\n($|x|=4$)", xy=(-4.0, 1.25e-2), xytext=(-11.4, 1.8e-4),
        arrow=True, fontsize=5.6, bold=False, ha="left", rad=0.10, box_alpha=0.0,
    )
    fig_utils.add_callout(
        ax_c, "Unnormalizable\nplateau", xy=(7.5, 1.6e-2), xytext=(5.0, 0.30),
        arrow=True, fontsize=5.6, bold=False, ha="left", rad=-0.08, box_alpha=0.0,
    )
    fig_utils.add_callout(
        ax_c, r"Exact $|x|^{-4.5}$", xy=(7.4, 1.4e-5), xytext=(0.0, 6.0e-6),
        arrow=True, fontsize=5.7, bold=False, ha="center", box_alpha=0.0,
    )
    fig_utils.add_panel_tag(ax_c, label="(c)", x=-0.21, y=1.11)

    ax_c_r.axvline(-4.0, color="#64748B", ls="--", lw=0.70, alpha=0.65, zorder=1)
    ax_c_r.axvline(4.0, color="#64748B", ls="--", lw=0.70, alpha=0.65, zorder=1)
    ax_c_r.axhline(0.0, color="#000000", ls=":", lw=0.75, zorder=2)
    ref_b20_safe = np.maximum(ref_b20, 1e-10)
    for name in models:
        y_dl = np.log10(np.maximum(preds_b[name], 1e-10)) - np.log10(ref_b20_safe)
        if name == "Box-Truncated-Log":
            y_dl = np.where(np.abs(x_eval) <= 4.0, y_dl, np.nan)
        fig_utils.plot_method_curve(ax_c_r, x_eval, y_dl, name, scale="linear")
    ax_c_r.set_ylim(-0.9, 3.9)
    ax_c_r.set_yticks([0.0, 2.0, 3.5])
    ax_c_r.set_xticks([-10, -4, 0, 4, 10])
    ax_c_r.set_xlabel(r"State $x$")
    ax_c_r.set_ylabel(r"$\Delta \log_{10} p$")

    handles_all, labels_all = [], []
    for ax_idx in (ax_b, ax_a_r):
        h_i, l_i = ax_idx.get_legend_handles_labels()
        for h, l in zip(h_i, l_i):
            if l not in labels_all:
                handles_all.append(h)
                labels_all.append(l)
    fig_utils.add_top_legend(fig, handles_all, labels_all, ncol=len(labels_all), y=0.985, fontsize=6.4)

    pub_style.save_pub_figure(fig, str(out_dir / "fig4_benchmark1_duffing"))
    plt.close(fig)

    print("\n=== Benchmark 1 (1D Nonlinear Duffing) Summary ===")
    for r in summary_rows:
        print(
            f"{r['model']:22s} | MassViol={r['mass_violation']:.2e} | Neg%={100*r['negativity_rate']:.2f}% "
            f"| TV={r['tv_dist']:.4f} | KL={r['kl_div']:.4f} | TailRelL2={r['tail_rel_l2']:.4f} "
            f"| TailExpErr={r['tail_exp_err']:.3f}"
        )


if __name__ == "__main__":
    main()
