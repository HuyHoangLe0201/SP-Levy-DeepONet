"""Generate Figure 8 (results/revision/fig8_nonlinear_2d_4d_and_diagnostics.pdf/.png).

Three-panel publication figure built strictly from saved Pass v18 checkpoints:
  (a) 2D nonlinear coupled Duffing bistable contour (SP-Levy-DeepONet vs. 2.5e5 Kanter MC)
  (b) 2D & 4D CKM radial tails (-5.70 and -7.70 slopes)
  (c) 4D non-separable isotropic characteristic function vs. separable modal approximation
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SKILL_SCRIPTS = Path("C:/Users/Le Huy Hoang/.gemini/config/skills/scientific-figures-tables/scripts")
if SKILL_SCRIPTS.exists() and str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))

import pub_style  # noqa: E402
from experiments import fig_utils  # noqa: E402
from experiments.run_benchmark3_highdim_and_inverse import BASE_M0, TEST_CASES_ND, _make_test_nd_phi  # noqa: E402
from experiments.run_revision_multidim import NL_TEST_CASES, _make_nl_phi, _simulate_nl_coupled_kanter_mc  # noqa: E402
from experiments.run_revision_verifications import _exact_isotropic_cf  # noqa: E402
from src.coupling_flow import AlphaConditionedCouplingFlow  # noqa: E402
from src.models_2d import Compactified2DGibbsDeepONet  # noqa: E402
from src.utils import set_seed  # noqa: E402


def _compute_or_load_fig8_cache(cache_path: Path, rev_dir: Path, m3_dir: Path, device: torch.device) -> dict[str, np.ndarray]:
    if cache_path.exists():
        cd = np.load(cache_path)
        if int(cd.get("schema_version", 0)) == 3 and "p2_bins" in cd and "drift_u" in cd and "cnt4" in cd:
            print(f"[Fig 8] Loaded plot cache from {cache_path}", flush=True)
            return dict(cd)

    print("[Fig 8] Computing 2D/4D Kanter MC & CF arrays for plot cache...", flush=True)
    tc2 = NL_TEST_CASES[1]  # NL_Bistable_17: a=0.55, c=0.25, b=0.75, alpha=1.70
    t_val = 1.5
    phi_2d = _make_nl_phi(tc2, 2, device)
    sp2d = Compactified2DGibbsDeepONet(
        num_sensors_per_axis=8, sensor_half_width=3.5, num_params=6,
        branch_hidden_dims=[64, 64], trunk_hidden_dims=[64, 64], latent_dim=48,
        fourier_features=16, ell=2.0, drift_degree_gamma=3, t_max=1.5, n_rad=42, n_ang=32,
    ).to(device)
    sp2d.load_state_dict(torch.load(rev_dir / "b4_2d_sp_levy_deeponet.pt", map_location=device, weights_only=True))
    sp2d.eval()

    g1 = np.linspace(-2.60, 2.60, 115)
    gx, gy = np.meshgrid(g1, g1, indexing="xy")
    pts_2d = np.stack([gx.ravel(), gy.ravel()], axis=-1)
    x_2d_t = torch.tensor(pts_2d, dtype=torch.float32, device=device).view(1, 1, -1, 2)
    t_t = torch.tensor([[[t_val]]], dtype=torch.float32, device=device)
    with torch.no_grad():
        lp_2d = sp2d.log_prob(x_2d_t, t_t, phi_2d).squeeze().cpu().numpy().reshape(gx.shape)
    log10_pred = lp_2d / math.log(10.0)

    # Principal synchronization axis u_sym = (1, 1)/sqrt(2) crossing both wells + orthogonal saddle u_perp
    u_dir = np.array([1.0, 1.0], dtype=np.float64) / math.sqrt(2.0)
    u_perp = np.array([1.0, -1.0], dtype=np.float64) / math.sqrt(2.0)
    s_slice = np.linspace(-2.35, 2.35, 95)
    pts_slice = s_slice[:, None] * u_dir[None, :]
    pts_perp = s_slice[:, None] * u_perp[None, :]
    with torch.no_grad():
        x_sl_t = torch.tensor(pts_slice, dtype=torch.float32, device=device).view(1, 1, -1, 2)
        p_sp_slice = sp2d.prob(x_sl_t, t_t, phi_2d).squeeze().cpu().numpy()
        x_pr_t = torch.tensor(pts_perp, dtype=torch.float32, device=device).view(1, 1, -1, 2)
        p_sp_perp = sp2d.prob(x_pr_t, t_t, phi_2d).squeeze().cpu().numpy()

    m0_2d = tc2["m0"] * np.array([1.0, -0.7], dtype=np.float64)
    s0_2d = np.full(2, tc2["s0"], dtype=np.float64)
    X2_mc = _simulate_nl_coupled_kanter_mc(
        2, t_val, m0_2d, s0_2d, tc2["a"], tc2["c"], tc2["b"], tc2["D"], tc2["alpha"], tc2["lam"],
        n_paths=250_000, dt=0.008, seed=125,
    )
    edges_h = np.linspace(-2.55, 2.55, 58)
    hist_2d, _, _ = np.histogram2d(X2_mc[:, 0], X2_mc[:, 1], bins=[edges_h, edges_h], density=True)
    cen_h = 0.5 * (edges_h[:-1] + edges_h[1:])
    hx, hy = np.meshgrid(cen_h, cen_h, indexing="xy")
    log10_mc = np.log10(np.maximum(hist_2d.T, 1e-6))

    # 2D coupled bistable Duffing vector field f(x) on coarse streamlines grid
    g_vf = np.linspace(-2.40, 2.40, 25)
    vfx, vfy = np.meshgrid(g_vf, g_vf, indexing="xy")
    r2_vf = vfx * vfx + vfy * vfy
    drift_u = tc2["a"] * vfx + tc2["c"] * (vfy - vfx) - tc2["b"] * r2_vf * vfx
    drift_v = tc2["a"] * vfy + tc2["c"] * (vfx - vfy) - tc2["b"] * r2_vf * vfy

    # Band-slice Kanter MC density along principal synchronization axis (|s_perp| <= 0.12) with 95% SE
    proj_par = X2_mc @ u_dir
    proj_prp = X2_mc @ u_perp
    band_half = 0.12
    in_band = np.abs(proj_prp) <= band_half
    s_edges_mc = np.linspace(-2.35, 2.35, 25)
    s_mc_cen = 0.5 * (s_edges_mc[:-1] + s_edges_mc[1:])
    cnt_sl, _ = np.histogram(proj_par[in_band], bins=s_edges_mc)
    band_area = (s_edges_mc[1] - s_edges_mc[0]) * (2.0 * band_half)
    p_mc_slice = cnt_sl / (len(X2_mc) * band_area)
    p_mc_slice_se = np.sqrt(np.maximum(cnt_sl, 1.0)) / (len(X2_mc) * band_area)

    nl_center = (0.15, 0.40, 0.65, 0.175, 1.66, 0.27)
    nl_scale = (0.35, 0.20, 0.20, 0.06, 0.20, 0.12)
    phi_4d = _make_nl_phi(tc2, 4, device)
    sp4d = AlphaConditionedCouplingFlow(
        dim=4, num_params=6, n_layers=4, branch_hidden_dims=[64, 64], coupling_hidden_dims=[64, 64],
        latent_dim=48, drift_degree_gamma=3, t_max=1.5, use_student_t_base=True,
        param_center=nl_center, param_scale=nl_scale,
    ).to(device)
    sp4d.load_state_dict(torch.load(rev_dir / "b5_4d_nl_sp_levy_flow.pt", map_location=device, weights_only=True))
    sp4d.eval()

    rng = np.random.default_rng(707)
    r_curve = np.geomspace(0.85, 9.5, 48)
    r_curve_t = torch.tensor(r_curve, dtype=torch.float32, device=device)
    rays2 = rng.normal(size=(48, 2))
    rays2 /= np.linalg.norm(rays2, axis=1, keepdims=True)
    x_r2 = (r_curve_t.view(1, len(r_curve), 1) * torch.tensor(rays2, dtype=torch.float32, device=device).view(48, 1, 2)).view(1, 1, -1, 2)
    rays4 = rng.normal(size=(48, 4))
    rays4 /= np.linalg.norm(rays4, axis=1, keepdims=True)
    x_r4 = (r_curve_t.view(1, len(r_curve), 1) * torch.tensor(rays4, dtype=torch.float32, device=device).view(48, 1, 4)).view(1, 1, -1, 4)
    with torch.no_grad():
        p2_rad = sp2d.prob(x_r2, t_t, phi_2d).view(48, len(r_curve)).mean(dim=0).cpu().numpy()
        p4_rad = sp4d.prob(x_r4, t_t, phi_4d).view(48, len(r_curve)).mean(dim=0).cpu().numpy()

    gl8_n, gl8_w = np.polynomial.legendre.leggauss(8)

    def _eval_shell_bin_avg(mdl, phi_obj, r_edges: np.ndarray, rays_np: np.ndarray, dim_v: int) -> np.ndarray:
        rays_t = torch.tensor(rays_np, dtype=torch.float32, device=device)
        out = np.zeros(len(r_edges) - 1, dtype=np.float64)
        for j in range(len(r_edges) - 1):
            r0_b, r1_b = float(r_edges[j]), float(r_edges[j + 1])
            rj = 0.5 * (r0_b + r1_b) + 0.5 * (r1_b - r0_b) * gl8_n
            wj = (rj ** (dim_v - 1)) * 0.5 * (r1_b - r0_b) * gl8_w
            wj /= np.sum(wj)
            rj_t = torch.tensor(rj, dtype=torch.float32, device=device)
            xj = (rj_t.view(1, 8, 1) * rays_t.view(len(rays_np), 1, dim_v)).view(1, 1, -1, dim_v)
            with torch.no_grad():
                pj = mdl.prob(xj, t_t, phi_obj).view(len(rays_np), 8).mean(dim=0).cpu().numpy()
            out[j] = float(np.sum(wj * pj))
        return out

    r_bins2 = np.geomspace(1.0, 8.2, 12)
    vol2 = math.pi * (r_bins2[1:] ** 2 - r_bins2[:-1] ** 2)
    cnt2, _ = np.histogram(np.linalg.norm(X2_mc, axis=1), bins=r_bins2)
    m2 = cnt2 >= 25
    r_mid2 = np.sqrt(r_bins2[:-1] * r_bins2[1:])[m2]
    p_mc2 = (cnt2 / (len(X2_mc) * vol2))[m2]
    p2_bins = _eval_shell_bin_avg(sp2d, phi_2d, r_bins2, rays2, 2)[m2]

    m0_4d = tc2["m0"] * np.array([1.0, -0.7, 1.0, -0.7], dtype=np.float64)
    s0_4d = np.full(4, tc2["s0"], dtype=np.float64)
    X4_mc = _simulate_nl_coupled_kanter_mc(
        4, t_val, m0_4d, s0_4d, tc2["a"], tc2["c"], tc2["b"], tc2["D"], tc2["alpha"], tc2["lam"],
        n_paths=250_000, dt=0.008, seed=225,
    )
    r_bins4 = np.geomspace(1.2, 6.2, 11)
    vol4 = 0.5 * (math.pi ** 2) * (r_bins4[1:] ** 4 - r_bins4[:-1] ** 4)
    cnt4, _ = np.histogram(np.linalg.norm(X4_mc, axis=1), bins=r_bins4)
    m4 = cnt4 >= 25
    r_mid4 = np.sqrt(r_bins4[:-1] * r_bins4[1:])[m4]
    p_mc4 = (cnt4 / (len(X4_mc) * vol4))[m4]
    p4_bins = _eval_shell_bin_avg(sp4d, phi_4d, r_bins4, rays4, 4)[m4]

    tc_cf = TEST_CASES_ND[1]
    m0_cf = tc_cf["m0_scale"] * BASE_M0[:4]
    s0_cf = np.full(4, tc_cf["s0"], dtype=np.float64)
    phi_cf = _make_test_nd_phi(tc_cf, 4, device)
    u_ray = np.array([0.80, -0.45, 0.35, -0.18], dtype=np.float64)
    u_ray /= np.linalg.norm(u_ray)
    s_grid = np.linspace(0.15, 3.5, 40)
    xi_ray = s_grid[:, None] * u_ray[None, :]
    phi_iso, phi_sep = _exact_isotropic_cf(xi_ray, 1.5, m0_cf, s0_cf, tc_cf["a"], tc_cf["c"], tc_cf["D"], tc_cf["alpha"], tc_cf["lam"])

    sp_cf = AlphaConditionedCouplingFlow(dim=4, num_params=6, n_layers=4, branch_hidden_dims=[64, 64], coupling_hidden_dims=[64, 64], latent_dim=48, drift_degree_gamma=1, t_max=1.5, use_student_t_base=True).to(device)
    sp_cf.load_state_dict(torch.load(m3_dir / "b3_4d_sp_levy_flow.pt", map_location=device, weights_only=True))
    sp_cf.eval()
    at_cf = AlphaConditionedCouplingFlow(dim=4, num_params=6, n_layers=4, branch_hidden_dims=[64, 64], coupling_hidden_dims=[64, 64], latent_dim=48, drift_degree_gamma=1, t_max=1.5, use_student_t_base=True, learnable_tail_df=True).to(device)
    at_cf.load_state_dict(torch.load(m3_dir / "b3_4d_adaptive_t_flow_nd.pt", map_location=device, weights_only=True))
    at_cf.eval()
    cnf_cf = AlphaConditionedCouplingFlow(dim=4, num_params=6, n_layers=4, branch_hidden_dims=[64, 64], coupling_hidden_dims=[64, 64], latent_dim=48, drift_degree_gamma=1, t_max=1.5, use_student_t_base=False).to(device)
    cnf_cf.load_state_dict(torch.load(m3_dir / "b3_4d_transition_cnf_nd.pt", map_location=device, weights_only=True))
    cnf_cf.eval()

    def _cf_mag(mdl: torch.nn.Module) -> np.ndarray:
        with torch.no_grad():
            x_s, _ = mdl.sample(32_768, t_t, phi_cf)
            X = x_s.squeeze().cpu().numpy().astype(np.float64)
        return np.abs(np.mean(np.exp(1j * (X @ xi_ray.T)), axis=0))

    mag_sp = _cf_mag(sp_cf)
    mag_at = _cf_mag(at_cf)
    mag_cnf = _cf_mag(cnf_cf)

    out_dict = {
        "schema_version": np.array(3),
        "gx": gx, "gy": gy, "log10_pred": log10_pred,
        "hx": hx, "hy": hy, "log10_mc": log10_mc,
        "g_vf": g_vf, "drift_u": drift_u, "drift_v": drift_v,
        "u_dir": u_dir, "s_slice": s_slice, "p_sp_slice": p_sp_slice, "p_sp_perp": p_sp_perp,
        "s_mc_cen": s_mc_cen, "p_mc_slice": p_mc_slice, "p_mc_slice_se": p_mc_slice_se,
        "r_curve": r_curve, "p2_rad": p2_rad, "p4_rad": p4_rad,
        "r_mid2": r_mid2, "p_mc2": p_mc2, "p2_bins": p2_bins, "cnt2": cnt2[m2],
        "r_mid4": r_mid4, "p_mc4": p_mc4, "p4_bins": p4_bins, "cnt4": cnt4[m4],
        "s_grid": s_grid, "phi_iso_abs": np.abs(phi_iso), "phi_sep_abs": np.abs(phi_sep),
        "mag_sp": mag_sp, "mag_at": mag_at, "mag_cnf": mag_cnf,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **out_dict)
    print(f"[Fig 8] Saved plot cache to {cache_path}", flush=True)
    return out_dict


def main() -> None:
    import json
    set_seed(42)
    device = torch.device("cpu")
    rev_dir = ROOT / "results" / "revision"
    m3_dir = ROOT / "results" / "milestone3"
    cache_path = rev_dir / "_plot_cache" / "fig8_multidim_cache.npz"
    cd = _compute_or_load_fig8_cache(cache_path, rev_dir, m3_dir, device)
    ver_s = json.loads((rev_dir / "verifications_summary.json").read_text(encoding="utf-8"))

    import matplotlib.patheffects as pe
    import matplotlib.ticker as mticker
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    from matplotlib.lines import Line2D

    fig, _dummy_ax, pal = fig_utils.make_paper_figure(
        nrows=1, ncols=1, aspect=0.71, style_fn=pub_style.apply_pub_style
    )
    fig.clf()
    fig.set_layout_engine(None)
    fig.set_size_inches(fig_utils.PAPER_WIDTH_IN, fig_utils.PAPER_WIDTH_IN * 0.71)

    gs_outer = GridSpec(
        2, 2, figure=fig, left=0.082, right=0.985, top=0.925, bottom=0.090,
        wspace=0.29, hspace=0.36,
    )

    def _split_col_8(spec, hr: tuple[float, float] = (2.00, 1.00), hs: float = 0.09, share_x: bool = True):
        gs_col = GridSpecFromSubplotSpec(2, 1, subplot_spec=spec, height_ratios=list(hr), hspace=hs)
        ax_top = fig.add_subplot(gs_col[0])
        ax_bot = fig.add_subplot(gs_col[1], sharex=ax_top if share_x else None)
        if share_x:
            ax_top.tick_params(labelbottom=False)
        ax_top.tick_params(colors="#000000", labelsize=6.5)
        ax_bot.tick_params(colors="#000000", labelsize=6.5)
        for ax_c in (ax_top, ax_bot):
            ax_c.xaxis.label.set_size(7.4)
            ax_c.yaxis.label.set_size(7.4)
            ax_c.title.set_size(7.9)
            ax_c.title.set_color("#000000")
        return ax_top, ax_bot

    ax_a, ax_a_sub = _split_col_8(gs_outer[0, 0], hr=(1.92, 1.00), hs=0.46, share_x=False)
    ax_b, ax_b_sub = _split_col_8(gs_outer[0, 1], hr=(2.02, 1.00), hs=0.09, share_x=True)
    ax_c, ax_c_sub = _split_col_8(gs_outer[1, 0], hr=(1.98, 1.00), hs=0.09, share_x=True)
    ax_d = fig.add_subplot(gs_outer[1, 1])
    ax_d.tick_params(colors="#000000", labelsize=6.5)
    ax_d.xaxis.label.set_size(7.4)
    ax_d.yaxis.label.set_size(7.4)
    ax_d.title.set_size(7.9)
    ax_d.title.set_color("#000000")

    # ------------------------------------------------------------------
    # Panel (a): 2D Nonlinear Contours + Clean Deterministic Streamlines + Slice
    # ------------------------------------------------------------------
    log10_pred = cd["log10_pred"]
    p_max = float(np.max(log10_pred))
    fill_levels = np.linspace(-3.4, p_max + 0.12, 17)
    cf_a8 = ax_a.contourf(cd["gx"], cd["gy"], np.clip(log10_pred, -3.4, p_max + 0.08), levels=fill_levels, cmap="YlGnBu_r", extend="both", alpha=0.86)
    c_levels = [-2.2, -1.5, -1.0, round(p_max - 0.055, 3)]
    ax_a.contour(cd["gx"], cd["gy"], log10_pred, levels=c_levels, colors="#005A9C", linewidths=1.35, linestyles="-", zorder=5)
    ax_a.contour(cd["hx"], cd["hy"], cd["log10_mc"], levels=c_levels, colors="#1B7837", linewidths=1.10, linestyles="--", zorder=6)

    # Deterministic outward/inward seed points eliminating origin saddle clutter
    seed_pts = []
    for ang_deg in (12, 32, 58, 78, 102, 128, 152, 192, 212, 238, 258, 282, 308, 332):
        rad_a = math.radians(ang_deg)
        seed_pts.append([2.26 * math.cos(rad_a), 2.26 * math.sin(rad_a)])
    for s_off in (-1.0, 1.0):
        seed_pts.append([0.28 * s_off, 0.14 * s_off])
        seed_pts.append([0.14 * s_off, 0.28 * s_off])
    ax_a.streamplot(
        cd["g_vf"], cd["g_vf"], cd["drift_u"], cd["drift_v"],
        start_points=np.asarray(seed_pts, dtype=float),
        integration_direction="forward",
        color=(0.0, 0.0, 0.0, 0.34),
        linewidth=0.45,
        arrowsize=0.62,
        arrowstyle="-|>",
        zorder=3,
    )
    u_dir = cd["u_dir"]
    ax_a.plot([-2.3 * u_dir[0], 2.3 * u_dir[0]], [-2.3 * u_dir[1], 2.3 * u_dir[1]], color="#000000", ls=":", lw=0.95, zorder=7)
    r_well = math.sqrt(0.55 / 0.75) / math.sqrt(2.0)
    ax_a.plot([-r_well, r_well], [-r_well, r_well], "P", color="#882255", mec="white", mew=0.5, ms=4.5, zorder=8)
    ax_a.plot([], [], color="#005A9C", lw=1.4, ls="-", label="2D SP-Levy")
    ax_a.plot([], [], color="#1B7837", lw=1.1, ls="--", label="Kanter MC")
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=5.1, handlelength=1.15, columnspacing=0.65, borderpad=0.05)
    divider_a8 = make_axes_locatable(ax_a)
    cax_a8 = divider_a8.append_axes("right", size="6.0%", pad=0.06)
    cb_a8 = fig.colorbar(cf_a8, cax=cax_a8, ticks=[-3.2, -1.8, -0.4])
    cb_a8.ax.set_yticklabels(["-3.2", "-1.8", "-0.4"], fontsize=5.2, color="#000000")
    cb_a8.ax.tick_params(length=1.8, pad=1.2, colors="#000000")
    cb_a8.outline.set_linewidth(0.55)
    cb_a8.set_label(r"$\log_{10}\hat{p}$", fontsize=6.0, color="#000000", labelpad=1.5)
    ax_a.set_xlim(-2.45, 2.45)
    ax_a.set_ylim(-2.45, 2.45)
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.set_xlabel(r"State $x_1$", labelpad=1.5)
    ax_a.set_ylabel(r"State $x_2$")
    ax_a.set_title(r"2D bistable $\log_{10} p$ ($t=1.5$)", pad=12)
    fig.canvas.draw()
    col0_box = gs_outer[0, 0].get_position(fig)
    ax_b_box = ax_b.get_position()
    fig.text(
        col0_box.x0 - 0.16 * col0_box.width,
        ax_b_box.y1 + 0.13 * ax_b_box.height,
        "(a)",
        fontsize=9.5,
        fontfamily="Times New Roman",
        fontweight="bold",
        color="#000000",
        va="top",
        ha="left",
    )

    (l_sl,) = ax_a_sub.plot(cd["s_slice"], cd["p_sp_slice"], color="#005A9C", lw=1.70, ls="-", label="Sym. axis", zorder=6)
    l_sl.set_path_effects([pe.Stroke(linewidth=2.3, foreground="white"), pe.Normal()])
    ax_a_sub.plot(cd["s_slice"], cd["p_sp_perp"], color="#57606A", lw=1.10, ls="--", label="Saddle", zorder=4)
    ax_a_sub.errorbar(
        cd["s_mc_cen"][::2], cd["p_mc_slice"][::2], yerr=1.96 * cd["p_mc_slice_se"][::2],
        fmt="o", color="#1B7837", mfc="white", mew=0.85, ms=2.8, elinewidth=0.65, capsize=1.2, zorder=7,
    )
    ax_a_sub.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, fontsize=4.8, handlelength=1.05, labelspacing=0.14, borderpad=0.14)
    ax_a_sub.set_xlim(-2.35, 2.35)
    ax_a_sub.set_ylim(-0.01, 0.35)
    ax_a_sub.set_yticks([0.0, 0.15, 0.30])
    ax_a_sub.set_xticks([-2, 0, 2])
    ax_a_sub.set_xlabel(r"Diagonal $s$ along $(1, 1)/\sqrt{2}$")
    ax_a_sub.set_ylabel(r"$p(s\hat{u})$")

    # ------------------------------------------------------------------
    # Panel (b): 2D & 4D CKM Tails + Log-Decade Shell Error
    # ------------------------------------------------------------------
    r_curve = cd["r_curve"]
    p2_rad = cd["p2_rad"]
    p4_rad = cd["p4_rad"]
    ax_b.loglog(r_curve, p2_rad, color="#0072B2", lw=1.95, ls="-", zorder=6, label="2D SP-Levy")
    ax_b.loglog(cd["r_mid2"], cd["p_mc2"], "o", color="#1B7837", ms=3.3, mfc="white", mew=0.95, zorder=7, label="2D Kanter MC")
    ax_b.loglog(r_curve, p4_rad, color="#D55E00", lw=1.75, ls="-.", zorder=5, label="4D SP-Levy-Flow")
    ax_b.loglog(cd["r_mid4"], cd["p_mc4"], "s", color="#882255", ms=3.0, mfc="white", mew=0.90, zorder=7, label="4D Kanter MC")
    fig_utils.add_loglog_slope_triangle(ax_b, 3.8, 6.8, float(np.interp(3.8, r_curve, p2_rad)) * 1.45, -5.70, r"$r^{-5.70}$", label_above=True, fontsize=5.6)
    fig_utils.add_loglog_slope_triangle(ax_b, 2.6, 4.4, float(np.interp(2.6, r_curve, p4_rad)) * 0.45, -7.70, r"$r^{-7.70}$", label_above=False, fontsize=5.6)
    ax_b.set_xlim(0.85, 9.5)
    ax_b.set_ylim(1.2e-8, 3.5e-1)
    ax_b.set_yticks([1e-7, 1e-4, 1e-1])
    ax_b.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_b.set_ylabel(r"Shell density $\bar{p}(r, 1.5)$")
    ax_b.set_title(r"2D & 4D CKM tails ($\alpha=1.70$)")
    ax_b.legend(loc="upper right", frameon=False, fontsize=5.1, handlelength=1.25, labelspacing=0.20, borderpad=0.14)
    ax_b.grid(True, which="major", alpha=0.14, lw=0.4)
    fig_utils.add_panel_tag(ax_b, "(b)", x=-0.16, y=1.13)

    ax_b_sub.axhline(0.0, color="#000000", ls=":", lw=0.75, zorder=2)
    mc2_band = np.log10(1.0 + 1.96 / np.sqrt(np.maximum(cd["cnt2"], 1.0)))
    mc4_band = np.log10(1.0 + 1.96 / np.sqrt(np.maximum(cd["cnt4"], 1.0)))
    ax_b_sub.fill_between(cd["r_mid2"], -mc2_band, mc2_band, color="#CBD5E1", alpha=0.65, lw=0, zorder=1)
    ax_b_sub.fill_between(cd["r_mid4"], -mc4_band, mc4_band, color="#E2E8F0", alpha=0.50, lw=0, zorder=0)
    dl2 = np.log10(np.maximum(cd["p2_bins"], 1e-30)) - np.log10(cd["p_mc2"])
    dl4 = np.log10(np.maximum(cd["p4_bins"], 1e-30)) - np.log10(cd["p_mc4"])
    ax_b_sub.semilogx(cd["r_mid2"], dl2, "-o", color="#0072B2", lw=1.25, ms=2.8, mfc="white", zorder=6)
    ax_b_sub.semilogx(cd["r_mid4"], dl4, "-.s", color="#D55E00", lw=1.25, ms=2.7, mfc="white", zorder=6)
    ax_b_sub.set_xscale("log")
    ax_b_sub.set_xticks([1, 2, 4, 8])
    ax_b_sub.set_xticklabels(["1", "2", "4", "8"])
    ax_b_sub.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_b_sub.set_ylim(-0.55, 0.35)
    ax_b_sub.set_yticks([-0.4, 0.0, 0.2])
    ax_b_sub.set_xlabel(r"Radius $\|x\|_2$")
    ax_b_sub.set_ylabel(r"$\Delta \log_{10}\bar{p}$")

    # ------------------------------------------------------------------
    # Panel (c): 4D Non-Separable CF Ray + Separable Discrepancy Floor
    # ------------------------------------------------------------------
    s_grid = cd["s_grid"]
    phi_iso_abs = cd["phi_iso_abs"]
    phi_sep_abs = cd["phi_sep_abs"]
    mag_sp = cd["mag_sp"]
    mag_at = cd["mag_at"]
    mag_cnf = cd["mag_cnf"]
    st_cnf = fig_utils.get_style("Transition-CNF-ND")

    ax_c.plot(s_grid, phi_iso_abs, color="#000000", lw=1.55, ls=":", zorder=9, label=r"Exact iso. $\phi_{\mathrm{iso}}$")
    ax_c.plot(s_grid, mag_sp, color="#0072B2", lw=2.0, ls="-", zorder=8, label="SP-Levy-Flow")
    ax_c.plot(s_grid, phi_sep_abs, color="#57606A", lw=1.25, ls="--", zorder=5, label=r"Separable $\phi_{\mathrm{sep}}$")
    ax_c.plot(s_grid, mag_at, color="#882255", lw=1.2, ls=(0, (3.8, 1.2, 1.0, 1.2)), zorder=6, label="Adaptive-t-Flow-ND")
    ax_c.plot(s_grid, mag_cnf, color=st_cnf["color"], lw=1.30, ls=st_cnf["ls"], zorder=4, label="Transition-CNF-ND")

    gap_sep = float(np.sqrt(np.mean((phi_iso_abs - phi_sep_abs) ** 2)))
    gap_sp = float(np.sqrt(np.mean((phi_iso_abs - mag_sp) ** 2)))
    idx_gap = 27
    fig_utils.add_callout(
        ax_c,
        f"Ray RMSE vs. exact:\nSP-Levy: {gap_sp:.3f} vs. Sep: {gap_sep:.3f}",
        xy=(float(s_grid[idx_gap]), float(phi_sep_abs[idx_gap])),
        xytext=(1.75, 0.06),
        arrow=True,
        fontsize=5.0,
        bold=False,
        ha="left",
        va="bottom",
        box_alpha=0.0,
    )
    ax_c.set_xlim(0.15, 3.5)
    ax_c.set_ylim(0.0, 1.14)
    ax_c.set_yticks([0.0, 0.5, 1.0])
    ax_c.set_ylabel(r"$|\phi(\xi, 1.5)|$")
    ax_c.set_title(r"4D non-separable CF ($c=0.70$)")
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, fontsize=5.0, handlelength=1.25, labelspacing=0.18, borderpad=0.18)
    ax_c.grid(True, alpha=0.14, lw=0.4)
    fig_utils.add_panel_tag(ax_c, "(c)", x=-0.16, y=1.13)

    diff_sep = phi_sep_abs - phi_iso_abs
    ax_c_sub.fill_between(s_grid, diff_sep, 0.0, color="#CBD5E1", alpha=0.72, lw=0, zorder=1)
    ax_c_sub.axhline(0.0, color="#000000", ls=":", lw=0.75, zorder=2)
    ax_c_sub.plot(s_grid, diff_sep, color="#57606A", lw=1.15, ls="--", zorder=4)
    ax_c_sub.plot(s_grid, mag_sp - phi_iso_abs, color="#0072B2", lw=1.65, ls="-", zorder=6)
    ax_c_sub.plot(s_grid, mag_at - phi_iso_abs, color="#882255", lw=1.10, ls=(0, (3.8, 1.2, 1.0, 1.2)), zorder=5)
    ax_c_sub.text(2.65, -0.043, "Sep. ref.", fontsize=4.9, color="#000000", ha="center", va="center")
    ax_c_sub.set_ylim(-0.11, 0.03)
    ax_c_sub.set_yticks([-0.10, -0.05, 0.0])
    ax_c_sub.set_xticks([0.5, 1.5, 2.5, 3.5])
    ax_c_sub.set_xlabel(r"Wavenumber $\|\xi\|_2$")
    ax_c_sub.set_ylabel(r"$\Delta |\phi|$")

    # ------------------------------------------------------------------
    # Panel (d): Ranked Paired Dot Plot of 4D & 6D 256-Wavevector Joint CF-RMSE
    # ------------------------------------------------------------------
    p1 = ver_s["part1_joint_nd"]
    gap4 = float(p1["iso_vs_sep_cf_gap"]["4"])
    gap6 = float(p1["iso_vs_sep_cf_gap"]["6"])
    by_dm = {(int(r["dim"]), r["model"]): r for r in p1["rows"]}

    op_order_8d = [
        ("SP-Levy-Flow", "SP-Levy"),
        ("Adaptive-t-Flow-ND", "Adapt.-t"),
        ("Fractional-KRnet-ND", "F-KRnet"),
        ("Levy-Score-ND", "Levy-Sc."),
        ("SMM-Operator-ND", "SMM"),
        ("Transition-CNF-ND", "T-CNF"),
        ("PAPS-GMD-ND", "PAPS"),
    ]
    y_pos_8d = np.arange(len(op_order_8d) - 1, -1, -1, dtype=float)

    ax_d.axvline(gap4, color="#475569", ls="--", lw=0.85, zorder=2)
    ax_d.axvline(gap6, color="#94A3B8", ls=":", lw=0.95, zorder=2)
    ax_d.text(gap4 * 0.88, 6.66, f"4D ref. ({gap4:.3f})", fontsize=4.8, color="#000000", ha="right", va="center")
    ax_d.text(gap6 * 1.12, 6.66, f"6D ({gap6:.3f})", fontsize=4.8, color="#000000", ha="left", va="center")

    for r_i, (m_k, _short_n) in enumerate(op_order_8d):
        yy = y_pos_8d[r_i]
        c4 = float(by_dm[(4, m_k)]["cf_rmse"])
        c6 = float(by_dm[(6, m_k)]["cf_rmse"])
        st_n = fig_utils.get_style(m_k)
        mk_n = fig_utils.METHOD_MARKERS.get(m_k, "o")
        is_hero_8 = m_k == "SP-Levy-Flow"
        ms4 = 5.4 if is_hero_8 else 4.2
        ms6 = 5.0 if is_hero_8 else 3.9
        ax_d.plot([c4, c6], [yy, yy], color="#94A3B8", lw=1.1, alpha=0.55, zorder=3)
        ax_d.semilogx([c4], [yy], marker=mk_n, color=st_n["color"], mec="#000000", mew=0.45, ms=ms4, ls="none", zorder=6)
        ax_d.semilogx([c6], [yy], marker=mk_n, color="white", mec=st_n["color"], mew=1.1, ms=ms6, ls="none", zorder=7)

    h_d8 = [
        Line2D([0], [0], marker="o", color="#475569", mec="#000000", mew=0.45, ms=4.2, ls="none", label="4D (filled)"),
        Line2D([0], [0], marker="o", color="white", mec="#475569", mew=1.10, ms=3.9, ls="none", label="6D (open)"),
    ]
    ax_d.legend(handles=h_d8, loc="lower left", frameon=False, fontsize=5.0, handletextpad=0.22, labelspacing=0.18, borderpad=0.12)
    ax_d.set_xscale("log")
    ax_d.set_xlim(0.008, 0.95)
    ax_d.set_ylim(-0.65, 7.10)
    ax_d.set_yticks(y_pos_8d)
    ax_d.set_yticklabels([lbl for _, lbl in op_order_8d], fontsize=5.8)
    ax_d.set_xticks([0.01, 0.03, 0.1, 0.3, 0.8])
    ax_d.set_xticklabels(["0.01", "0.03", "0.1", "0.3", "0.8"])
    ax_d.xaxis.set_minor_locator(mticker.NullLocator())
    ax_d.set_xlabel(r"256-wavevector CF-RMSE $\downarrow$")
    ax_d.set_title("4D & 6D joint CF vs. separable reference")
    ax_d.grid(True, axis="x", which="major", alpha=0.14, lw=0.4)
    fig_utils.add_panel_tag(ax_d, "(d)", x=-0.16, y=1.10)

    for ax_s in (ax_a, ax_a_sub, ax_b, ax_b_sub, ax_c, ax_c_sub, ax_d):
        ax_s.spines["top"].set_visible(False)
        ax_s.spines["right"].set_visible(False)

    out_base = str(rev_dir / "fig8_nonlinear_2d_4d_and_diagnostics")
    pub_style.save_pub_figure(fig, out_base)
    plt.close(fig)
    print(f"Saved Figure 8 -> {out_base}.pdf and .png (ray RMSE SP={gap_sp:.4f}, Sep={gap_sep:.4f})", flush=True)


if __name__ == "__main__":
    main()
