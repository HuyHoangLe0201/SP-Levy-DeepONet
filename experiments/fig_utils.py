"""Shared publication-grade plotting utilities for SP-Levy-DeepONet & SP-Levy-Flow.

Enforces exact physical page widths (6.50 in = 11pt article with 1.0 in margins),
Times New Roman + STIX math in pure black (#000000), TrueType PDF embedding
(pdf.fonttype=42), colorblind- and grayscale-distinct stroke/marker encodings,
haloed focal curves, log-log slope triangles, tail-zone shading, and clean
double-arrow speedup/variance callouts.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

SKILL_SCRIPTS = Path("C:/Users/Le Huy Hoang/.gemini/config/skills/scientific-figures-tables/scripts")
if SKILL_SCRIPTS.exists() and str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))

import pub_style  # noqa: E402

BLACK = "#000000"
PAPER_WIDTH_IN = 6.50

# Colorblind-safe, high-contrast (>= 4.5:1 on white) canonical curve styles.
# Intentionally avoids low-contrast yellow (#F0E442) on white paper.
METHOD_STYLES: dict[str, dict[str, Any]] = {
    "Reference": {
        "color": BLACK,
        "ls": (0, (1.2, 1.5)),
        "lw": 1.70,
        "z": 9,
        "halo": False,
    },
    "SP-Levy-DeepONet": {
        "color": "#0072B2",
        "ls": "-",
        "lw": 2.25,
        "z": 8,
        "halo": True,
    },
    "SP-Levy-Flow": {
        "color": "#0072B2",
        "ls": "-",
        "lw": 2.25,
        "z": 8,
        "halo": True,
    },
    "Levy-Score-Operator": {
        "color": "#009E73",
        "ls": (0, (5.2, 1.8)),
        "lw": 1.35,
        "z": 6,
        "halo": False,
    },
    "Levy-Score-ND": {
        "color": "#009E73",
        "ls": (0, (5.2, 1.8)),
        "lw": 1.35,
        "z": 6,
        "halo": False,
    },
    "Adaptive-t-Flow": {
        "color": "#882255",
        "ls": (0, (3.8, 1.2, 1.0, 1.2, 1.0, 1.2)),
        "lw": 1.35,
        "z": 6,
        "halo": False,
    },
    "Adaptive-t-Flow-ND": {
        "color": "#882255",
        "ls": (0, (3.8, 1.2, 1.0, 1.2, 1.0, 1.2)),
        "lw": 1.35,
        "z": 6,
        "halo": False,
    },
    "SMM-Operator": {
        "color": "#D97706",
        "ls": (0, (3.0, 1.5)),
        "lw": 1.30,
        "z": 5,
        "halo": False,
    },
    "SMM-Operator-ND": {
        "color": "#D97706",
        "ls": (0, (3.0, 1.5)),
        "lw": 1.30,
        "z": 5,
        "halo": False,
    },
    "Fractional-KRnet": {
        "color": "#D55E00",
        "ls": "-.",
        "lw": 1.30,
        "z": 5,
        "halo": False,
    },
    "Fractional-KRnet-ND": {
        "color": "#D55E00",
        "ls": "-.",
        "lw": 1.30,
        "z": 5,
        "halo": False,
    },
    "Score-PINN-Operator": {
        "color": "#6A51A3",
        "ls": (0, (2.2, 1.2)),
        "lw": 1.25,
        "z": 4,
        "halo": False,
    },
    "Score-PINN-ND": {
        "color": "#6A51A3",
        "ls": (0, (2.2, 1.2)),
        "lw": 1.25,
        "z": 4,
        "halo": False,
    },
    "PAPS-GMD": {
        "color": "#CC79A7",
        "ls": (0, (4.5, 1.4, 1.0, 1.4)),
        "lw": 1.20,
        "z": 3,
        "halo": False,
    },
    "PAPS-GMD-ND": {
        "color": "#CC79A7",
        "ls": (0, (4.5, 1.4, 1.0, 1.4)),
        "lw": 1.20,
        "z": 3,
        "halo": False,
    },
    "Transition-CNF": {
        "color": "#2B8CBE",
        "ls": (0, (1.2, 1.2)),
        "lw": 1.25,
        "z": 3,
        "halo": False,
    },
    "Transition-CNF-ND": {
        "color": "#2B8CBE",
        "ls": (0, (1.2, 1.2)),
        "lw": 1.25,
        "z": 3,
        "halo": False,
    },
    "Box-Truncated-Log": {
        "color": "#57606A",
        "ls": (0, (2.5, 1.3)),
        "lw": 1.20,
        "z": 3,
        "halo": False,
    },
    "Soft-Penalty-DeepONet": {
        "color": "#993404",
        "ls": (0, (5.2, 1.4, 1.2, 1.4)),
        "lw": 1.20,
        "z": 2,
        "halo": False,
    },
}

METHOD_MARKERS: dict[str, str] = {
    "SP-Levy-DeepONet": "o",
    "SP-Levy-Flow": "o",
    "Levy-Score-Operator": "s",
    "Levy-Score-ND": "s",
    "Adaptive-t-Flow": "D",
    "Adaptive-t-Flow-ND": "D",
    "SMM-Operator": "^",
    "SMM-Operator-ND": "^",
    "Score-PINN-Operator": "v",
    "Score-PINN-ND": "v",
    "Fractional-KRnet": "P",
    "Fractional-KRnet-ND": "P",
    "PAPS-GMD": "<",
    "PAPS-GMD-ND": "<",
    "Transition-CNF": ">",
    "Transition-CNF-ND": ">",
    "Box-Truncated-Log": "X",
    "Soft-Penalty-DeepONet": "H",
    "Single-Instance-PINN*": "*",
}


def make_line_marker_handle(
    method_key: str,
    label: str | None = None,
    ms: float = 4.2,
    mew: float = 0.45,
) -> mpl.lines.Line2D:
    """Create a legend handle pairing canonical line style/color with its marker."""
    from matplotlib.lines import Line2D

    if method_key == "Single-Instance-PINN*":
        return Line2D(
            [0],
            [0],
            color="#D55E00",
            ls="none",
            marker=METHOD_MARKERS[method_key],
            markersize=ms + 1.4,
            markeredgecolor=BLACK,
            markeredgewidth=mew,
            label=label if label is not None else method_key,
        )
    st = get_style(method_key)
    mk = METHOD_MARKERS.get(method_key, "o")
    return Line2D(
        [0],
        [0],
        color=st["color"],
        linestyle=st["ls"],
        linewidth=st["lw"],
        marker=mk,
        markersize=ms,
        markerfacecolor=st["color"],
        markeredgecolor=BLACK,
        markeredgewidth=mew,
        label=label if label is not None else method_key,
    )


def make_paper_figure(
    nrows: int = 1,
    ncols: int = 2,
    aspect: float = 0.43,
    width_in: float = PAPER_WIDTH_IN,
    style_fn: Any = None,
):
    """Initialize a publication figure sized exactly to 6.50 in paper textwidth."""
    apply_fn = style_fn if style_fn is not None else pub_style.apply_pub_style
    fig, axes, pal = apply_fn(venue="ieee", cols=2, nrows=nrows, ncols=ncols, aspect=aspect)
    fig.set_size_inches(width_in, width_in * aspect)
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "text.color": BLACK,
            "axes.labelcolor": BLACK,
            "axes.edgecolor": BLACK,
            "xtick.color": BLACK,
            "ytick.color": BLACK,
            "legend.labelcolor": BLACK,
            "axes.titlesize": 8.4,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.8,
            "axes.linewidth": 0.70,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "grid.alpha": 0.14,
            "grid.linewidth": 0.45,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    ax_list = np.atleast_1d(axes).ravel()
    for ax in ax_list:
        ax.tick_params(colors=BLACK, which="both", labelsize=7.2)
        ax.xaxis.label.set_size(8.2)
        ax.yaxis.label.set_size(8.2)
        ax.title.set_size(8.4)
        ax.title.set_color(BLACK)
    return fig, axes, pal


def get_style(method_key: str) -> dict[str, Any]:
    """Return canonical visual style dictionary for a given method or reference."""
    if method_key not in METHOD_STYLES:
        raise KeyError(f"Unknown method style key: {method_key}")
    return dict(METHOD_STYLES[method_key])


def plot_method_curve(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    method_key: str,
    label: str | None = None,
    scale: str = "linear",
    y_floor: float | None = None,
):
    """Plot a curve with canonical style, masking non-positive entries on log scales."""
    st = get_style(method_key)
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if scale in {"semilogy", "loglog"}:
        floor = 1e-12 if y_floor is None else float(y_floor)
        y_arr = np.where(y_arr > floor, y_arr, np.nan)
    kw: dict[str, Any] = {
        "color": st["color"],
        "linestyle": st["ls"],
        "linewidth": st["lw"],
        "zorder": st["z"],
    }
    if label is not None:
        kw["label"] = label
    if scale == "semilogy":
        (line,) = ax.semilogy(x_arr, y_arr, **kw)
    elif scale == "loglog":
        (line,) = ax.loglog(x_arr, y_arr, **kw)
    else:
        (line,) = ax.plot(x_arr, y_arr, **kw)
    if st.get("halo", False):
        line.set_path_effects(
            [pe.Stroke(linewidth=st["lw"] + 1.25, foreground="white"), pe.Normal()]
        )
    return line


def plot_mc_markers(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    label: str,
    step: int = 1,
    scale: str = "linear",
    ms: float = 3.0,
):
    """Overlay hollow forest-green Monte Carlo reference markers above curves."""
    xs = np.asarray(x, dtype=float)[::step]
    ys = np.asarray(y, dtype=float)[::step]
    kw = {
        "marker": "o",
        "linestyle": "none",
        "color": "#1B7837",
        "markersize": ms,
        "markerfacecolor": "white",
        "markeredgewidth": 0.95,
        "label": label,
        "zorder": 10,
    }
    if scale == "semilogy":
        return ax.semilogy(xs, ys, **kw)[0]
    if scale == "loglog":
        return ax.loglog(xs, ys, **kw)[0]
    return ax.plot(xs, ys, **kw)[0]


def add_panel_tag(
    ax: plt.Axes,
    tag: str | None = None,
    x: float = -0.14,
    y: float = 1.10,
    label: str | None = None,
) -> None:
    """Place a uniform 9.5 pt bold black Times New Roman panel tag."""
    text_val = label if label is not None else (tag if tag is not None else "(a)")
    ax.text(
        x,
        y,
        text_val,
        transform=ax.transAxes,
        fontsize=9.5,
        fontfamily="Times New Roman",
        fontweight="bold",
        color=BLACK,
        va="top",
        ha="left",
    )


def add_top_legend(
    fig: plt.Figure,
    handles: list,
    labels: list[str],
    ncol: int = 5,
    y: float = 1.10,
    fontsize: float = 6.8,
) -> None:
    """Attach a balanced frame-free legend centered above all panels."""
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        frameon=False,
        fontsize=fontsize,
        handlelength=1.9,
        columnspacing=1.05,
        handletextpad=0.45,
        labelcolor=BLACK,
    )


def shade_tail_band(
    ax: plt.Axes,
    y_low: float = 1e-6,
    y_high: float = 1e-2,
    color: str = "#EFF4F8",
) -> None:
    """Lightly tint the tail evaluation probability band behind curves."""
    ax.axhspan(y_low, y_high, color=color, alpha=0.85, zorder=0, lw=0)


def mark_box_cutoff(
    ax: plt.Axes,
    x_cut: float = 4.0,
    x_limit: float | None = None,
) -> None:
    """Mark bounded-box truncation walls at +/- x_cut and subtly shade exterior."""
    for sgn in (-1.0, 1.0):
        ax.axvline(sgn * x_cut, color="#64748B", ls="--", lw=0.75, alpha=0.65, zorder=1)
    if x_limit is not None and x_limit > x_cut:
        ax.axvspan(-x_limit, -x_cut, color="#F8FAFC", alpha=0.85, zorder=0, lw=0)
        ax.axvspan(x_cut, x_limit, color="#F8FAFC", alpha=0.85, zorder=0, lw=0)


def add_callout(
    ax: plt.Axes,
    text: str,
    xy: tuple[float, float],
    xytext: tuple[float, float] | None = None,
    arrow: bool = True,
    fontsize: float = 6.5,
    bold: bool = False,
    ha: str = "left",
    va: str = "center",
    rad: float = 0.0,
    box_alpha: float = 0.93,
) -> None:
    """Annotate physical or asymptotic insight in black with clean white halo."""
    bbox = {"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": box_alpha}
    if not arrow or xytext is None:
        pos = xy if xytext is None else xytext
        ax.text(
            pos[0],
            pos[1],
            text,
            fontsize=fontsize,
            fontfamily="Times New Roman",
            fontweight="bold" if bold else "normal",
            color=BLACK,
            ha=ha,
            va=va,
            bbox=bbox,
            zorder=11,
        )
        return
    ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        fontsize=fontsize,
        fontfamily="Times New Roman",
        fontweight="bold" if bold else "normal",
        color=BLACK,
        ha=ha,
        va=va,
        bbox=bbox,
        arrowprops={
            "arrowstyle": "-|>,head_length=0.32,head_width=0.16",
            "color": BLACK,
            "lw": 0.68,
            "connectionstyle": f"arc3,rad={rad}",
            "shrinkA": 1.5,
            "shrinkB": 1.5,
        },
        zorder=11,
    )


def add_loglog_slope_triangle(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y0: float,
    power: float,
    label: str,
    label_above: bool = True,
    fontsize: float = 6.5,
) -> None:
    """Draw a reference power-law slope triangle between x0 and x1 in log-log coordinates."""
    y1 = y0 * ((x1 / x0) ** power)
    if (power >= 0 and label_above) or (power < 0 and not label_above):
        pts_x = [x0, x0, x1, x0]
        pts_y = [y0, y1, y1, y0]
        tx = math.sqrt(x0 * x1)
        ty = y1 * 1.15 if power >= 0 else y1 * 0.76
        va = "bottom" if power >= 0 else "top"
        ha = "center"
    else:
        pts_x = [x0, x1, x1, x0]
        pts_y = [y0, y0, y1, y0]
        if power < 0 and label_above:
            tx = math.sqrt(x0 * x1)
            ty = y0 * 1.18
            va = "bottom"
            ha = "center"
        else:
            tx = x1 * 1.05
            ty = math.sqrt(y0 * y1)
            va = "center"
            ha = "left"
    ax.loglog(pts_x, pts_y, color=BLACK, lw=0.75, ls="-", zorder=10)
    ax.text(
        tx,
        ty,
        label,
        fontsize=fontsize,
        fontfamily="Times New Roman",
        color=BLACK,
        ha=ha,
        va=va,
        bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.90},
        zorder=11,
    )


def add_double_arrow_bracket(
    ax: plt.Axes,
    xy1: tuple[float, float],
    xy2: tuple[float, float],
    text: str,
    text_pos: tuple[float, float],
    fontsize: float = 6.6,
    bold: bool = True,
    ha: str = "center",
    va: str = "center",
) -> None:
    """Draw a clean <-> comparison arrow between two data points with label."""
    ax.annotate(
        "",
        xy=xy2,
        xytext=xy1,
        arrowprops={"arrowstyle": "<->,head_length=0.35,head_width=0.18", "color": BLACK, "lw": 0.85},
        zorder=11,
    )
    ax.text(
        text_pos[0],
        text_pos[1],
        text,
        fontsize=fontsize,
        fontfamily="Times New Roman",
        fontweight="bold" if bold else "normal",
        color=BLACK,
        ha=ha,
        va=va,
        bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.90},
        zorder=11,
    )


def upright_clabels(texts: list[Any]) -> list[Any]:
    """Enforce upright rotation (|angle| <= 90 deg), Times New Roman, and pure black on contour labels."""
    for txt in texts:
        ang = ((float(txt.get_rotation()) + 180.0) % 360.0) - 180.0
        if ang > 90.0:
            ang -= 180.0
        elif ang < -90.0:
            ang += 180.0
        txt.set_rotation(ang)
        txt.set_color(BLACK)
        txt.set_fontfamily("Times New Roman")
    return texts


def interp_contour_x(
    x_1d: np.ndarray,
    y_1d: np.ndarray,
    z_2d: np.ndarray,
    level: float,
    y_target: float,
) -> tuple[float, float]:
    """Interpolate exact (x, y_target) position along a monotonic 2D contour level."""
    x_arr = np.asarray(x_1d, dtype=float)
    y_arr = np.asarray(y_1d, dtype=float)
    z_arr = np.asarray(z_2d, dtype=float)
    i0 = int(np.searchsorted(y_arr, y_target))
    if i0 <= 0:
        row = z_arr[0]
        y_act = float(y_arr[0])
    elif i0 >= len(y_arr):
        row = z_arr[-1]
        y_act = float(y_arr[-1])
    else:
        y0, y1 = float(y_arr[i0 - 1]), float(y_arr[i0])
        w = (y_target - y0) / max(y1 - y0, 1e-12)
        row = (1.0 - w) * z_arr[i0 - 1] + w * z_arr[i0]
        y_act = float(y_target)
    if row[0] > row[-1]:
        x_val = float(np.interp(level, row[::-1], x_arr[::-1]))
    else:
        x_val = float(np.interp(level, row, x_arr))
    return (x_val, y_act)


def add_inset_colorbar(
    fig: plt.Figure,
    ax: plt.Axes,
    mappable: Any,
    bounds: tuple[float, float, float, float],
    ticks: list[float],
    title: str = "",
    tick_labels: list[str] | None = None,
    bg_bounds: tuple[float, float, float, float] | None = None,
    fontsize: float = 5.0,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: Any = None,
) -> mpl.colorbar.Colorbar:
    """Attach a crisp white-backed horizontal rectangular colorbar inset inside a 2D contour axis."""
    from matplotlib.patches import FancyBboxPatch

    if bg_bounds is not None:
        bx, by, bw, bh = bg_bounds
        patch = FancyBboxPatch(
            (bx, by),
            bw,
            bh,
            boxstyle="round,pad=0.015",
            transform=ax.transAxes,
            facecolor="white",
            edgecolor="#CBD5E1",
            linewidth=0.45,
            alpha=0.94,
            zorder=9,
        )
        ax.add_patch(patch)

    cb_mappable = mappable
    if vmin is not None and vmax is not None and cmap is not None:
        cb_mappable = mpl.cm.ScalarMappable(
            norm=mpl.colors.Normalize(vmin=float(vmin), vmax=float(vmax)),
            cmap=cmap,
        )
        cb_mappable.set_array([])
    elif hasattr(mappable, "levels") and hasattr(mappable, "cmap") and len(mappable.levels) >= 2:
        cb_mappable = mpl.cm.ScalarMappable(
            norm=mpl.colors.Normalize(vmin=float(mappable.levels[0]), vmax=float(mappable.levels[-1])),
            cmap=mappable.cmap,
        )
        cb_mappable.set_array([])

    cax = ax.inset_axes(list(bounds), zorder=10)
    cb = fig.colorbar(cb_mappable, cax=cax, orientation="horizontal", ticks=ticks)
    if tick_labels is not None:
        cb.set_ticklabels(tick_labels)
    cb.ax.xaxis.set_tick_params(labelsize=fontsize, pad=0.8, length=1.8, width=0.55, colors=BLACK)
    cb.outline.set_linewidth(0.50)
    cb.outline.set_edgecolor(BLACK)
    if title:
        cax.set_title(title, fontsize=fontsize + 0.4, pad=2.0, color=BLACK)
    return cb


def save_figure(fig: plt.Figure, out_base: str) -> tuple[str, str]:
    """Save figure via pub_style dual vector-PDF + 300-DPI PNG pipeline."""
    return pub_style.save_pub_figure(fig, out_base)
