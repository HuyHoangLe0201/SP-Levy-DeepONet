"""Generate Figure 1: Compact 4-stage visual architecture diagram for SP-Levy-DeepONet.

Draws a publication-grade 6.50 in x 3.35 in Nature-style schematic with custom
vector illustrations for all four pipeline stages, zero benchmark numbers,
strict Type-42 Times New Roman / STIX black typography, and programmatic checks
verifying zero text overlaps and >= 3.0 px inner card padding.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
import numpy as np

# Ensure skill pub_style helper is importable so style & lint rules stay consistent
_PUB_STYLE_DIR = Path(
    r"C:\Users\Le Huy Hoang\.gemini\config\skills\scientific-figures-tables\scripts"
)
if str(_PUB_STYLE_DIR) not in sys.path:
    sys.path.insert(0, str(_PUB_STYLE_DIR))

from pub_style import apply_pub_style, save_pub_figure  # noqa: E402


# Okabe-Ito muted architectural palette (all text strictly #000000)
C_INK = "#000000"
C_SLATE = "#334155"
C_LINE = "#64748B"

C_STAGE1_BG = "#F4F7FB"
C_STAGE1_ED = "#2B5B84"
C_STAGE1_HD = "#DCE7F5"

C_STAGE2A_BG = "#F3FAF8"
C_STAGE2A_ED = "#007A5E"
C_STAGE2A_HD = "#D4EFE7"

C_STAGE2B_BG = "#FBF6FA"
C_STAGE2B_ED = "#9A3D72"
C_STAGE2B_HD = "#F1DCE9"

C_STAGE3_BG = "#F6F8FC"
C_STAGE3_ED = "#0072B2"
C_STAGE3_HD = "#D8E8F8"

C_STAGE4_BG = "#FFF8F2"
C_STAGE4_ED = "#C25900"
C_STAGE4_HD = "#FDE5CF"

C_RAIL_BG = "#F3F4F6"
C_RAIL_ED = "#4B5563"

C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_ORANGE = "#D55E00"
C_PURPLE = "#9A3D72"
C_GOLD = "#B7791F"


def _add_card(
    ax: plt.Axes,
    box_records: list[dict[str, Any]],
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 1.0,
    pad: float = 0.0,
    rounding: float = 1.1,
    zorder: int = 1,
    ls: str = "-",
    track_id: str | None = None,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    if track_id is not None:
        box_records.append({"id": track_id, "patch": patch})
    return patch


def _add_text(
    ax: plt.Axes,
    text_records: list[dict[str, Any]],
    x: float,
    y: float,
    s: str,
    fontsize: float = 6.3,
    weight: str = "normal",
    ha: str = "center",
    va: str = "center",
    zorder: int = 8,
    parent_box: str | None = None,
    linespacing: float = 1.12,
) -> plt.Text:
    txt = ax.text(
        x,
        y,
        s,
        fontsize=fontsize,
        fontweight=weight,
        color=C_INK,
        ha=ha,
        va=va,
        zorder=zorder,
        linespacing=linespacing,
        family="Times New Roman",
    )
    text_records.append({"text": txt, "parent_box": parent_box, "label": s})
    return txt


def _add_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = C_SLATE,
    lw: float = 1.0,
    rad: float = 0.0,
    style: str = "-|>",
    mutation_scale: float = 8.0,
    ls: str = "-",
    zorder: int = 6,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style,
        mutation_scale=mutation_scale,
        linewidth=lw,
        linestyle=ls,
        color=color,
        zorder=zorder,
    )
    ax.add_patch(arr)


def _draw_stage1(
    ax: plt.Axes,
    box_records: list[dict[str, Any]],
    text_records: list[dict[str, Any]],
) -> None:
    # Outer Stage 1 panel (0.8 .. 19.8, y: 6.5 .. 50.2)
    _add_card(
        ax, box_records, 0.8, 6.5, 19.0, 43.7,
        fc=C_STAGE1_BG, ec=C_STAGE1_ED, lw=1.05, rounding=1.3, zorder=1,
        track_id="stage1_outer",
    )
    _add_card(
        ax, box_records, 1.2, 46.8, 18.2, 3.0,
        fc=C_STAGE1_HD, ec="none", rounding=0.8, zorder=2,
        track_id="stage1_hdr",
    )
    _add_text(
        ax, text_records, 10.3, 48.3,
        "Operator Inputs",
        fontsize=6.8, weight="bold", parent_box="stage1_hdr",
    )

    # Top Sub-card: Branch Net (Operator Conditioning)
    _add_card(
        ax, box_records, 1.5, 21.8, 17.6, 24.4,
        fc="#FFFFFF", ec=C_STAGE1_ED, lw=0.75, rounding=0.9, zorder=2,
        track_id="stage1_branch",
    )
    _add_text(
        ax, text_records, 10.3, 44.7,
        r"$\Phi = (p_0, \theta, \alpha, \lambda)$",
        fontsize=6.0, parent_box="stage1_branch",
    )

    # Custom artwork: p_0(x) curve with 7 sensor pins
    xs = np.linspace(-2.5, 2.5, 80)
    ys_curve = np.exp(-0.55 * (xs - 0.15) ** 2) + 0.30 * np.exp(-1.5 * (xs + 1.0) ** 2)
    x_plot = 2.7 + (xs + 2.5) / 5.0 * 15.2
    y_base = 38.0
    y_plot = y_base + 4.7 * (ys_curve / np.max(ys_curve))
    ax.plot([2.4, 18.2], [y_base, y_base], color=C_LINE, lw=0.7, ls="-", zorder=4)
    ax.fill_between(x_plot, y_base, y_plot, color=C_STAGE1_HD, alpha=0.85, zorder=3)
    ax.plot(x_plot, y_plot, color=C_BLUE, lw=1.25, ls="-", zorder=4)
    pin_idx = np.linspace(8, 71, 7, dtype=int)
    for idx in pin_idx:
        px, py = x_plot[idx], y_plot[idx]
        ax.plot([px, px], [y_base, py], color=C_ORANGE, lw=0.65, ls=":", zorder=4)
        ax.scatter([px], [py], s=7.5, color=C_ORANGE, edgecolor=C_INK, lw=0.35, zorder=5)
    _add_text(
        ax, text_records, 10.3, 36.5,
        r"Sensors $p_0(x_k)$ & params",
        fontsize=5.5, parent_box="stage1_branch",
    )
    _add_arrow(ax, (7.65, 35.4), (7.65, 33.6), color=C_SLATE, lw=0.85, mutation_scale=6.0)

    # Tapered 4-layer Branch MLP diagram -> b(\Phi)
    layer_x = [3.5, 6.2, 8.9, 11.6]
    layer_counts = [5, 4, 3, 2]
    layer_coords: list[list[tuple[float, float]]] = []
    yc_mlp = 30.2
    for lx, cnt in zip(layer_x, layer_counts):
        dy = 1.15
        ys_nodes = yc_mlp + (np.arange(cnt) - (cnt - 1) / 2.0) * dy
        pts = [(lx, float(yv)) for yv in ys_nodes]
        layer_coords.append(pts)
    for i in range(len(layer_coords) - 1):
        for p_a in layer_coords[i]:
            for p_b in layer_coords[i + 1]:
                ax.plot(
                    [p_a[0], p_b[0]], [p_a[1], p_b[1]],
                    color="#94A3B8", lw=0.45, ls="-", zorder=3,
                )
    for pts in layer_coords:
        for px, py in pts:
            ax.add_patch(Circle((px, py), radius=0.42, fc="#E2ECF7", ec=C_BLUE, lw=0.6, zorder=5))

    _add_arrow(ax, (12.3, yc_mlp), (14.7, yc_mlp), color=C_BLUE, lw=0.95, mutation_scale=6.5)
    # Latent vector bar b(Phi)
    _add_card(
        ax, box_records, 15.0, 27.8, 2.7, 4.8,
        fc=C_STAGE1_HD, ec=C_BLUE, lw=0.75, rounding=0.4, zorder=4,
        track_id="stage1_bvec",
    )
    for k in range(3):
        yk = 29.0 + k * 1.2
        ax.plot([15.3, 17.4], [yk, yk], color=C_BLUE, lw=0.45, ls="-", zorder=5)
    _add_text(
        ax, text_records, 16.35, 26.2,
        r"$\mathbf{b}(\Phi)$",
        fontsize=6.2, weight="bold", parent_box="stage1_branch",
    )
    _add_text(
        ax, text_records, 7.55, 23.6,
        "Branch MLP",
        fontsize=5.8, weight="bold", parent_box="stage1_branch",
    )

    # Bottom Sub-card: Trunk Net (Unbounded Query)
    _add_card(
        ax, box_records, 1.5, 7.3, 17.6, 13.7,
        fc="#FFFFFF", ec=C_STAGE1_ED, lw=0.75, rounding=0.9, zorder=2,
        track_id="stage1_trunk",
    )
    _add_text(
        ax, text_records, 10.3, 19.3,
        r"Query $(x, t) \in \mathbb{R}^d \times [0,T]$",
        fontsize=5.8, weight="bold", parent_box="stage1_trunk",
    )

    # Perspective 2D mesh grid
    gx0, gy0 = 2.6, 10.8
    for row in range(4):
        frac = row / 3.0
        xl = gx0 + frac * 1.2
        xr = xl + 6.4
        yy = gy0 + frac * 3.8
        ax.plot([xl, xr], [yy, yy], color=C_LINE, lw=0.55, ls="-", zorder=4)
    for col in range(5):
        frac = col / 4.0
        xb = gx0 + frac * 6.4
        xt = xb + 1.2
        ax.plot([xb, xt], [gy0, gy0 + 3.8], color=C_LINE, lw=0.55, ls="-", zorder=4)
    ax.scatter([6.4], [12.7], s=14, color=C_TEAL, edgecolor=C_INK, lw=0.45, zorder=5)

    _add_arrow(ax, (10.6, 12.7), (12.8, 12.7), color=C_TEAL, lw=0.95, mutation_scale=6.5)
    _add_card(
        ax, box_records, 13.1, 10.7, 5.0, 4.0,
        fc="#E2F2EC", ec=C_TEAL, lw=0.75, rounding=0.5, zorder=4,
        track_id="stage1_tau",
    )
    _add_text(
        ax, text_records, 15.6, 12.7,
        r"$\boldsymbol{\tau}(x,t)$",
        fontsize=6.2, weight="bold", parent_box="stage1_tau",
    )
    _add_text(
        ax, text_records, 10.3, 8.7,
        "Trunk Net",
        fontsize=5.8, weight="bold", parent_box="stage1_trunk",
    )


def _draw_stage2(
    ax: plt.Axes,
    box_records: list[dict[str, Any]],
    text_records: list[dict[str, Any]],
) -> None:
    # Outer Stage 2 panel (22.8 .. 51.2, y: 6.5 .. 50.2)
    _add_card(
        ax, box_records, 22.8, 6.5, 28.4, 43.7,
        fc="#F8FAFC", ec=C_SLATE, lw=1.05, rounding=1.3, zorder=1,
        track_id="stage2_outer",
    )
    _add_card(
        ax, box_records, 23.2, 46.8, 27.6, 3.0,
        fc="#E2E8F0", ec="none", rounding=0.8, zorder=2,
        track_id="stage2_hdr",
    )
    _add_text(
        ax, text_records, 37.0, 48.3,
        "Dual-Regime Tail-Matched Operator",
        fontsize=6.8, weight="bold", parent_box="stage2_hdr",
    )

    # --- Top Regime: Low Dim (d <= 3) Compactified Gibbs ---
    _add_card(
        ax, box_records, 23.5, 27.6, 27.0, 18.6,
        fc=C_STAGE2A_BG, ec=C_STAGE2A_ED, lw=0.85, rounding=0.9, zorder=2,
        track_id="stage2_lowd",
    )
    _add_card(
        ax, box_records, 23.9, 43.2, 26.2, 2.5,
        fc=C_STAGE2A_HD, ec="none", rounding=0.6, zorder=3,
        track_id="stage2_lowd_hdr",
    )
    _add_text(
        ax, text_records, 37.0, 44.45,
        r"Low Dim ($d \leq 3$): Compactified Gibbs",
        fontsize=5.8, weight="bold", parent_box="stage2_lowd_hdr",
    )

    # Vector artwork aligned cleanly on y = 36.4: R^d patch -> B_1(0) disk -> fusion card
    cx, cy, r_disk = 32.8, 36.4, 3.4
    for k in range(4):
        off = k * 0.73
        ax.plot([24.0, 26.2], [35.3 + off, 35.3 + off], color=C_LINE, lw=0.45, ls="-", alpha=0.75, zorder=4)
        ax.plot([24.0 + off, 24.0 + off], [35.3, 37.5], color=C_LINE, lw=0.45, ls="-", alpha=0.75, zorder=4)
    _add_text(
        ax, text_records, 25.1, 33.4,
        r"$\mathbb{R}^d$",
        fontsize=6.0, parent_box="stage2_lowd",
    )
    _add_arrow(ax, (26.5, 36.4), (29.0, 36.4), color=C_TEAL, lw=0.95, mutation_scale=6.5)
    _add_text(
        ax, text_records, 27.75, 38.2,
        r"$u(x)$",
        fontsize=5.6, parent_box="stage2_lowd",
    )

    # Stereographic quadratic-radial concentric rings on B_1(0)
    ax.add_patch(Circle((cx, cy), radius=r_disk, fc="#FFFFFF", ec=C_TEAL, lw=1.05, zorder=4))
    theta = np.linspace(0, 2 * np.pi, 90)
    for r_phys in [0.45, 1.0, 2.0, 4.5]:
        u_r = r_disk * (2.0 * r_phys) / (1.0 + np.sqrt(1.0 + 4.0 * r_phys * r_phys))
        ax.plot(
            cx + u_r * np.cos(theta), cy + u_r * np.sin(theta),
            color=C_TEAL, lw=0.45, ls="--", alpha=0.75, zorder=5,
        )
    for ang in np.linspace(0, np.pi, 4, endpoint=False):
        ax.plot(
            [cx - r_disk * np.cos(ang), cx + r_disk * np.cos(ang)],
            [cy - r_disk * np.sin(ang), cy + r_disk * np.sin(ang)],
            color="#94A3B8", lw=0.38, ls="-", zorder=4,
        )
    # Symmetric 8-angle x 3-ring Gauss-Legendre polar quadrature nodes on B_1(0)
    gl_u = r_disk * np.array([0.28, 0.58, 0.84])
    for ur in gl_u:
        for ang in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False) + np.pi / 8.0:
            ax.scatter(
                [cx + ur * np.cos(ang)], [cy + ur * np.sin(ang)],
                s=3.8, color=C_ORANGE, zorder=6,
            )
    _add_text(
        ax, text_records, cx, 30.1,
        r"$B_1(0)$ Quadrature",
        fontsize=5.5, parent_box="stage2_lowd",
    )

    # Fusion pill + normalization Z(t)
    _add_arrow(ax, (36.5, 36.4), (38.5, 36.4), color=C_TEAL, lw=0.95, mutation_scale=6.5)
    _add_card(
        ax, box_records, 38.8, 33.2, 11.0, 6.4,
        fc="#FFFFFF", ec=C_TEAL, lw=0.75, rounding=0.6, zorder=4,
        track_id="stage2_fusion",
    )
    _add_text(
        ax, text_records, 44.3, 37.7,
        r"$\tilde{s} = s_{\mathrm{NO}} + \psi_{\mathrm{env}}$",
        fontsize=5.8, parent_box="stage2_fusion",
    )
    _add_text(
        ax, text_records, 44.3, 35.1,
        r"$\hat{p} = e^{\tilde{s}} / Z(t)$",
        fontsize=5.8, weight="bold", parent_box="stage2_fusion",
    )
    _add_text(
        ax, text_records, 44.3, 30.1,
        r"$x(u) = \mu + \ell u / (1 - \|u\|_2^2)$",
        fontsize=5.5, parent_box="stage2_lowd",
    )

    # --- Bottom Regime: High Dim (d >= 4) alpha-Mixture Coupling Flow ---
    _add_card(
        ax, box_records, 23.5, 7.3, 27.0, 19.3,
        fc=C_STAGE2B_BG, ec=C_STAGE2B_ED, lw=0.85, rounding=0.9, zorder=2,
        track_id="stage2_highd",
    )
    _add_card(
        ax, box_records, 23.9, 23.6, 26.2, 2.5,
        fc=C_STAGE2B_HD, ec="none", rounding=0.6, zorder=3,
        track_id="stage2_highd_hdr",
    )
    _add_text(
        ax, text_records, 37.0, 24.85,
        r"High Dim ($d \geq 4$): Mixture Coupling Flow",
        fontsize=5.8, weight="bold", parent_box="stage2_highd_hdr",
    )

    # Heavy-tailed Student-t + Gaussian base curve on left
    zz = np.linspace(-3.0, 3.0, 70)
    p_gauss = np.exp(-0.65 * zz ** 2)
    p_mix = 0.55 * p_gauss + 0.45 / (1.0 + 0.55 * zz ** 2) ** 1.15
    x_z = 24.3 + (zz + 3.0) / 6.0 * 5.8
    y_b0 = 14.3
    ax.plot([24.1, 30.3], [y_b0, y_b0], color=C_LINE, lw=0.65, ls="-", zorder=4)
    ax.plot(x_z, y_b0 + 4.4 * p_gauss, color=C_LINE, lw=0.7, ls="--", zorder=4)
    ax.fill_between(x_z, y_b0, y_b0 + 4.8 * p_mix, color=C_STAGE2B_HD, alpha=0.85, zorder=3)
    ax.plot(x_z, y_b0 + 4.8 * p_mix, color=C_PURPLE, lw=1.15, ls="-", zorder=5)
    _add_text(
        ax, text_records, 24.0, 12.6,
        r"$p_Z = (1 - \pi_{\mathrm{mix}})\mathcal{N} + \pi_{\mathrm{mix}} t_{\kappa}$",
        fontsize=4.9, ha="left", parent_box="stage2_highd",
    )

    # Reversible 2-rail coupling block T_theta
    _add_arrow(ax, (30.5, 16.9), (32.5, 16.9), color=C_PURPLE, lw=0.95, mutation_scale=6.5)
    _add_card(
        ax, box_records, 32.8, 13.7, 7.4, 6.6,
        fc="#FFFFFF", ec=C_PURPLE, lw=0.8, rounding=0.6, zorder=4,
        track_id="stage2_flow",
    )
    # Upper rail z_1, lower rail z_2 with connected cross coupling block and directional rail arrowheads
    _add_arrow(ax, (33.5, 18.7), (39.7, 18.7), color=C_PURPLE, lw=0.95, mutation_scale=5.5, zorder=5)
    _add_arrow(ax, (33.5, 15.1), (39.7, 15.1), color=C_BLUE, lw=0.95, mutation_scale=5.5, zorder=5)
    ax.plot([34.5, 34.5, 35.1], [18.7, 16.9, 16.9], color=C_SLATE, lw=0.65, ls="-", zorder=5)
    _add_card(
        ax, box_records, 35.1, 16.0, 2.8, 1.8,
        fc=C_STAGE2B_HD, ec=C_PURPLE, lw=0.6, rounding=0.3, zorder=6,
        track_id="stage2_flow_st",
    )
    _add_text(
        ax, text_records, 36.5, 16.9,
        r"$s_l, t_l$",
        fontsize=5.3, zorder=7, parent_box="stage2_flow_st",
    )
    ax.plot([37.9, 38.6, 38.6], [16.9, 16.9, 15.1], color=C_SLATE, lw=0.65, ls="-", zorder=5)
    ax.scatter([38.6], [15.1], s=32, fc="#FFFFFF", ec=C_BLUE, lw=0.75, zorder=6)
    _add_text(
        ax, text_records, 38.6, 15.1,
        r"$\odot$", fontsize=4.8, zorder=7, parent_box="stage2_flow",
    )
    _add_text(
        ax, text_records, 36.5, 21.5,
        r"Reversible $T$",
        fontsize=5.7, weight="bold", parent_box="stage2_highd",
    )

    # Target bimodal density on right
    _add_arrow(ax, (40.5, 16.9), (42.5, 16.9), color=C_PURPLE, lw=0.95, mutation_scale=6.5)
    xx = np.linspace(-3.0, 3.0, 70)
    p_bi = 0.65 * np.exp(-1.5 * (xx - 1.15) ** 2) + 0.55 * np.exp(-1.5 * (xx + 1.15) ** 2) + 0.14 / (1 + 0.4 * xx ** 2)
    x_out = 42.9 + (xx + 3.0) / 6.0 * 6.6
    ax.plot([42.7, 49.7], [y_b0, y_b0], color=C_LINE, lw=0.65, ls="-", zorder=4)
    ax.fill_between(x_out, y_b0, y_b0 + 4.8 * (p_bi / np.max(p_bi)), color=C_STAGE2B_HD, alpha=0.85, zorder=3)
    ax.plot(x_out, y_b0 + 4.8 * (p_bi / np.max(p_bi)), color=C_PURPLE, lw=1.15, ls="-", zorder=5)
    _add_text(
        ax, text_records, 46.2, 12.6,
        r"$\hat{p} = T_{\#} p_Z$",
        fontsize=5.5, parent_box="stage2_highd",
    )

    # Bottom Jacobian log-density equation
    _add_text(
        ax, text_records, 37.0, 9.45,
        r"$\log \hat{p}(x,t) = \log p_Z(T^{-1}(x)) + \log |\det \nabla_x T^{-1}(x)|$",
        fontsize=5.3, parent_box="stage2_highd",
    )


def _draw_stage3(
    ax: plt.Axes,
    box_records: list[dict[str, Any]],
    text_records: list[dict[str, Any]],
) -> None:
    # Outer Stage 3 panel (54.2 .. 74.0, y: 6.5 .. 50.2)
    _add_card(
        ax, box_records, 54.2, 6.5, 19.8, 43.7,
        fc=C_STAGE3_BG, ec=C_STAGE3_ED, lw=1.05, rounding=1.3, zorder=1,
        track_id="stage3_outer",
    )
    _add_card(
        ax, box_records, 54.6, 46.8, 19.0, 3.0,
        fc=C_STAGE3_HD, ec="none", rounding=0.8, zorder=2,
        track_id="stage3_hdr",
    )
    _add_text(
        ax, text_records, 64.1, 48.3,
        "Normalized Density",
        fontsize=6.8, weight="bold", parent_box="stage3_hdr",
    )

    # Waterfall plot card (y: 25.0 .. 46.2)
    _add_card(
        ax, box_records, 54.9, 25.0, 18.4, 21.2,
        fc="#FFFFFF", ec=C_STAGE3_ED, lw=0.75, rounding=0.9, zorder=2,
        track_id="stage3_waterfall",
    )
    _add_text(
        ax, text_records, 64.1, 44.6,
        r"$\hat{p}(x, t) = \exp(\ell(x, t))$",
        fontsize=6.1, weight="bold", parent_box="stage3_waterfall",
    )

    # 3-slice space-time density evolution waterfall (t_0 -> t_1 -> t_2)
    xx = np.linspace(-3.2, 3.2, 90)
    slices = [
        (0.0, np.exp(-1.5 * xx ** 2), "#93C5FD", C_BLUE, r"$t_0$"),
        (1.0, 0.55 * np.exp(-1.1 * (xx - 0.9) ** 2) + 0.50 * np.exp(-1.1 * (xx + 0.9) ** 2) + 0.08 / (1 + 0.35 * xx ** 2), "#60A5FA", C_TEAL, r"$t_1$"),
        (2.0, 0.68 * np.exp(-1.4 * (xx - 1.35) ** 2) + 0.62 * np.exp(-1.4 * (xx + 1.35) ** 2) + 0.14 / (1 + 0.28 * xx ** 2), "#BFDBFE", C_ORANGE, r"$t_2$"),
    ]
    for idx, prof, fcol, ecol, tlbl in slices:
        x_base = 56.9 + idx * 0.80
        y_base = 34.4 - idx * 3.1
        x_s = x_base + (xx + 3.2) / 6.4 * 12.1
        y_s = y_base + 6.4 * (prof / np.max(prof))
        ax.plot([x_base, x_base + 12.1], [y_base, y_base], color=C_LINE, lw=0.6, ls="-", zorder=4 + idx * 2)
        ax.fill_between(x_s, y_base, y_s, color=fcol, alpha=0.52, zorder=4 + idx * 2)
        ax.plot(x_s, y_s, color=ecol, lw=1.15, ls="-", zorder=5 + idx * 2)
        _add_text(
            ax, text_records, x_base + 12.5, y_base + 0.4,
            tlbl, fontsize=5.4, ha="left", parent_box="stage3_waterfall",
        )
    # Time direction indicator neatly parallel to slice starts with explicit 't' label
    _add_arrow(ax, (55.3, 34.6), (56.8, 28.4), color=C_SLATE, lw=0.8, mutation_scale=5.5, zorder=9)
    _add_text(
        ax, text_records, 55.3, 36.1,
        r"$t$", fontsize=5.6, weight="bold", parent_box="stage3_waterfall",
    )
    _add_text(
        ax, text_records, 64.1, 26.4,
        "Space–time heavy-tail evolution",
        fontsize=5.4, parent_box="stage3_waterfall",
    )

    # Three Hard-Invariant Pills (y: 12.8 .. 24.0)
    pills = [
        (20.6, r"Positivity: $\hat{p} > 0$"),
        (16.9, r"Unit Mass: $\int_{\mathbb{R}^d} \hat{p}\,\mathrm{d}x = 1$"),
        (13.2, r"Tail Match: $r^{d+\kappa}\hat{p} \to C_t(\omega)$"),
    ]
    for idx, (py, plabel) in enumerate(pills):
        pid = f"stage3_pill_{idx}"
        _add_card(
            ax, box_records, 55.1, py, 18.0, 3.1,
            fc="#FFFFFF", ec=C_BLUE, lw=0.65, rounding=0.7, zorder=3,
            track_id=pid,
        )
        _add_text(
            ax, text_records, 64.1, py + 1.55,
            plabel, fontsize=5.55 if idx == 2 else 5.7, weight="bold", parent_box=pid,
        )

    # Test-time bypass pill at bottom (y: 7.5 .. 12.1)
    _add_card(
        ax, box_records, 55.1, 7.5, 18.0, 4.6,
        fc="#E6F4EE", ec=C_TEAL, lw=0.8, rounding=0.8, zorder=3,
        track_id="stage3_test",
    )
    _add_text(
        ax, text_records, 64.1, 9.8,
        "Test-Time: Direct Forward Pass\n(Zero PIDE Quadrature)",
        fontsize=5.5, weight="bold", parent_box="stage3_test",
    )


def _draw_stage4(
    ax: plt.Axes,
    box_records: list[dict[str, Any]],
    text_records: list[dict[str, Any]],
) -> None:
    # Outer Stage 4 panel (77.0 .. 99.2, y: 6.5 .. 50.2)
    _add_card(
        ax, box_records, 77.0, 6.5, 22.2, 43.7,
        fc=C_STAGE4_BG, ec=C_STAGE4_ED, lw=1.05, rounding=1.3, zorder=1,
        track_id="stage4_outer",
    )
    _add_card(
        ax, box_records, 77.4, 46.8, 21.4, 3.0,
        fc=C_STAGE4_HD, ec="none", rounding=0.8, zorder=2,
        track_id="stage4_hdr",
    )
    _add_text(
        ax, text_records, 88.1, 48.3,
        "Training-Only Physics & MIS",
        fontsize=6.8, weight="bold", parent_box="stage4_hdr",
    )

    # --- Top Sub-card: Gauge-Centered Log-PIDE ---
    _add_card(
        ax, box_records, 77.7, 27.6, 20.8, 18.6,
        fc="#FFFFFF", ec=C_STAGE4_ED, lw=0.75, rounding=0.9, zorder=2,
        track_id="stage4_gauge",
    )
    _add_card(
        ax, box_records, 78.1, 43.2, 20.0, 2.5,
        fc=C_STAGE4_HD, ec="none", rounding=0.6, zorder=3,
        track_id="stage4_gauge_hdr",
    )
    _add_text(
        ax, text_records, 88.1, 44.45,
        r"Gauge Log-PIDE ($\|y\|_2 \leq \varepsilon$)",
        fontsize=5.9, weight="bold", parent_box="stage4_gauge_hdr",
    )

    # Artwork: Two vertically offset gauge curves collapsing cleanly on center x = 88.1
    xg = np.linspace(79.0, 97.2, 60)
    base_wave = 1.0 * np.cos(0.42 * (xg - 88.1))
    y_center = 37.1
    ax.plot(xg, y_center + base_wave + 1.95, color=C_LINE, lw=0.75, ls="--", zorder=4)
    ax.plot(xg, y_center + base_wave - 1.95, color=C_LINE, lw=0.75, ls=":", zorder=4)
    ax.plot(xg, y_center + base_wave, color=C_ORANGE, lw=1.35, ls="-", zorder=5)
    # Symmetric vertical gauge centering arrows aligned cleanly along x = 88.1
    _add_arrow(ax, (88.1, 39.95), (88.1, 38.35), color=C_SLATE, lw=0.8, mutation_scale=5.5)
    _add_arrow(ax, (88.1, 36.25), (88.1, 37.85), color=C_SLATE, lw=0.8, mutation_scale=5.5)
    _add_text(
        ax, text_records, 88.1, 41.8,
        r"Eliminate $\dot{Z}(t)/Z(t)$ drift",
        fontsize=5.4, parent_box="stage4_gauge",
    )

    _add_text(
        ax, text_records, 88.1, 32.8,
        r"$\partial_t \ell = \partial_t \tilde{s} - \mathbb{E}_{\hat{p}}[\partial_t \tilde{s}]$",
        fontsize=5.9, weight="bold", parent_box="stage4_gauge",
    )
    _add_text(
        ax, text_records, 88.1, 29.4,
        r"Local core $\Rightarrow (f_{\mathrm{eff}}, D_{\mathrm{eff}})$",
        fontsize=5.6, parent_box="stage4_gauge",
    )

    # --- Bottom Sub-card: Dual-Defensive MIS ---
    _add_card(
        ax, box_records, 77.7, 7.3, 20.8, 19.3,
        fc="#FFFFFF", ec=C_STAGE4_ED, lw=0.75, rounding=0.9, zorder=2,
        track_id="stage4_mis",
    )
    _add_card(
        ax, box_records, 78.1, 23.6, 20.0, 2.5,
        fc=C_STAGE4_HD, ec="none", rounding=0.6, zorder=3,
        track_id="stage4_mis_hdr",
    )
    _add_text(
        ax, text_records, 88.1, 24.85,
        r"Dual-Defensive MIS ($\|y\|_2 > \varepsilon$)",
        fontsize=5.9, weight="bold", parent_box="stage4_mis_hdr",
    )

    # Artwork: Heavy-tailed density with modal core + far tail point x + curved bridge arc + local pair
    xm = np.linspace(-2.5, 3.5, 80)
    pm = 0.85 * np.exp(-1.9 * (xm + 1.0) ** 2) + 0.18 / (1.0 + 0.35 * (xm + 1.0) ** 2)
    x_m = 78.8 + (xm + 2.5) / 6.0 * 18.6
    y_m0 = 15.0
    ax.plot([78.6, 97.6], [y_m0, y_m0], color=C_LINE, lw=0.65, ls="-", zorder=4)
    ax.fill_between(x_m, y_m0, y_m0 + 5.2 * (pm / np.max(pm)), color=C_STAGE4_HD, alpha=0.85, zorder=3)
    ax.plot(x_m, y_m0 + 5.2 * (pm / np.max(pm)), color=C_ORANGE, lw=1.15, ls="-", zorder=5)
    # Modal core dot and far tail query dot
    core_x, core_y = 83.3, y_m0 + 5.0
    tail_x, tail_y = 95.3, y_m0 + 0.45
    ax.scatter([core_x], [core_y], s=14, color=C_BLUE, edgecolor=C_INK, lw=0.35, zorder=7)
    ax.scatter([tail_x], [tail_y], s=14, color=C_ORANGE, edgecolor=C_INK, lw=0.35, zorder=7)
    # Channel 1 local symmetric pair around x
    ax.plot([tail_x - 1.3, tail_x + 1.3], [tail_y + 0.65, tail_y + 0.65], color=C_TEAL, lw=0.85, ls="-", zorder=6)
    ax.scatter([tail_x - 1.3, tail_x + 1.3], [tail_y + 0.65, tail_y + 0.65], s=6, color=C_TEAL, zorder=7)
    # Channel 2 clean single-headed bridge arc above local segment to modal core
    _add_arrow(ax, (tail_x - 0.3, tail_y + 1.15), (core_x + 0.55, core_y + 0.05), color=C_BLUE, lw=1.0, rad=0.34, style="-|>", mutation_scale=6.5, zorder=7)
    _add_text(
        ax, text_records, core_x - 2.1, core_y + 0.55,
        r"Core $Z_b$", fontsize=4.9, ha="right", parent_box="stage4_mis",
    )
    _add_text(
        ax, text_records, tail_x, tail_y + 1.95,
        r"Tail $x$", fontsize=4.9, ha="center", parent_box="stage4_mis",
    )
    _add_text(
        ax, text_records, 89.5, 21.7,
        r"Tail-to-Core Bridge",
        fontsize=5.4, weight="bold", parent_box="stage4_mis",
    )

    _add_text(
        ax, text_records, 88.1, 12.6,
        r"$q_{x,t} = (1 - \omega)\tilde{\nu}_\varepsilon + \omega\hat{p}_{\mathrm{prop}}$",
        fontsize=5.9, parent_box="stage4_mis",
    )
    _add_card(
        ax, box_records, 78.7, 8.1, 18.8, 2.7,
        fc=C_STAGE4_HD, ec=C_STAGE4_ED, lw=0.65, rounding=0.5, zorder=3,
        track_id="stage4_cv_pill",
    )
    _add_text(
        ax, text_records, 88.1, 9.45,
        r"Uniform Variance: $\mathrm{CV}^2 = \mathcal{O}(N_{\min}^{-1})$",
        fontsize=5.35, weight="bold", parent_box="stage4_cv_pill",
    )


def _draw_connectors_and_rail(
    ax: plt.Axes,
    box_records: list[dict[str, Any]],
    text_records: list[dict[str, Any]],
) -> None:
    # 3 bold collinear horizontal equator arrows across wide 3.0-unit stage gutters
    _add_arrow(ax, (19.95, 27.1), (22.65, 27.1), color=C_SLATE, lw=1.35, mutation_scale=9.0)
    _add_arrow(ax, (51.35, 27.1), (54.05, 27.1), color=C_SLATE, lw=1.35, mutation_scale=9.0)
    _add_arrow(ax, (74.15, 27.1), (76.85, 27.1), color=C_ORANGE, lw=1.35, mutation_scale=9.0)

    # Clean open-margin orthogonal backpropagation bus at y = 2.8
    ax.plot([88.1, 88.1], [6.5, 2.8], color=C_ORANGE, lw=1.1, ls="--", zorder=4)
    ax.plot([10.3, 88.1], [2.8, 2.8], color=C_ORANGE, lw=1.1, ls="--", zorder=4)
    ax.scatter([37.0], [2.8], s=10, color=C_ORANGE, zorder=5)
    _add_arrow(ax, (37.0, 2.8), (37.0, 6.45), color=C_ORANGE, lw=1.1, ls="--", mutation_scale=7.5)
    _add_arrow(ax, (10.3, 2.8), (10.3, 6.45), color=C_ORANGE, lw=1.1, ls="--", mutation_scale=7.5)

    # Centered white label pill cleanly seated on horizontal bus (x: 43.5 .. 81.5)
    _add_card(
        ax, box_records, 43.5, 1.2, 38.0, 3.2,
        fc="#FFFFFF", ec=C_ORANGE, lw=0.75, rounding=0.7, zorder=6,
        track_id="rail_label_pill",
    )
    _add_text(
        ax, text_records, 62.5, 2.8,
        r"Training-Only Structural Backpropagation ($\nabla_\vartheta \mathcal{L}_{\mathrm{SP}}$)",
        fontsize=6.1, weight="bold", zorder=8, parent_box="rail_label_pill",
    )


def _assert_zero_overlaps(
    fig: plt.Figure,
    box_records: list[dict[str, Any]],
    text_records: list[dict[str, Any]],
    min_pad_px: float = 3.0,
) -> None:
    """Verify zero text-to-text overlaps and >= min_pad_px containment inside parent cards."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    text_bboxes = []
    for rec in text_records:
        bb = rec["text"].get_window_extent(renderer=renderer)
        text_bboxes.append((rec, bb))

    errors: list[str] = []

    # 1. Pairwise text-vs-text overlap check
    for i in range(len(text_bboxes)):
        rec_i, bb_i = text_bboxes[i]
        for j in range(i + 1, len(text_bboxes)):
            rec_j, bb_j = text_bboxes[j]
            if bb_i.overlaps(bb_j):
                errors.append(
                    f"OVERLAP: {rec_i['label']!r} ({bb_i.bounds}) "
                    f"vs {rec_j['label']!r} ({bb_j.bounds})"
                )

    # 2. Containment check inside parent FancyBboxPatch
    box_map = {rec["id"]: rec["patch"].get_window_extent(renderer=renderer) for rec in box_records}
    for rec, tbb in text_bboxes:
        pid = rec["parent_box"]
        if pid is None:
            continue
        if pid not in box_map:
            errors.append(f"UNKNOWN_BOX: {pid!r} for {rec['label']!r}")
            continue
        pbb = box_map[pid]
        margins = (
            tbb.x0 - pbb.x0,
            pbb.x1 - tbb.x1,
            tbb.y0 - pbb.y0,
            pbb.y1 - tbb.y1,
        )
        if min(margins) < min_pad_px:
            errors.append(
                f"MARGIN<{min_pad_px}: {rec['label']!r} in {pid!r}: "
                f"L={margins[0]:.1f}, R={margins[1]:.1f}, "
                f"B={margins[2]:.1f}, T={margins[3]:.1f}"
            )

    if errors:
        raise RuntimeError("Layout checks failed:\n  " + "\n  ".join(errors))


def main() -> None:
    fig, ax, _ = apply_pub_style(venue="neurips", cols=2, nrows=1, ncols=1, aspect=3.35 / 6.50)
    fig.set_layout_engine(None)
    fig.set_size_inches(6.50, 3.35)
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 51.5)
    ax.set_aspect("equal")
    ax.axis("off")

    box_records: list[dict[str, Any]] = []
    text_records: list[dict[str, Any]] = []

    _draw_stage1(ax, box_records, text_records)
    _draw_stage2(ax, box_records, text_records)
    _draw_stage3(ax, box_records, text_records)
    _draw_stage4(ax, box_records, text_records)
    _draw_connectors_and_rail(ax, box_records, text_records)

    _assert_zero_overlaps(fig, box_records, text_records, min_pad_px=3.0)

    out_base = Path(__file__).resolve().parent.parent / "results" / "milestone1" / "fig1_architecture_overview"
    out_base.parent.mkdir(parents=True, exist_ok=True)
    pdf_path, png_path = save_pub_figure(fig, str(out_base))
    plt.close(fig)
    print(f"Generated Figure 1: {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
