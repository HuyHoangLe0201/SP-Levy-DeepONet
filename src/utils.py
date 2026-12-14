"""Reproducibility, config loading, device resolution, and Gauss-Legendre utilities."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

LOGGER = logging.getLogger("sp_levy_deeponet")


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_device(requested: str = "cuda") -> torch.device:
    """Resolve requested device with graceful fallback from CUDA to CPU."""
    req = (requested or "cpu").lower()
    if req.startswith("cuda") and torch.cuda.is_available():
        device = torch.device(req)
    else:
        if req.startswith("cuda"):
            LOGGER.info("Requested device '%s' unavailable; falling back to CPU.", requested)
        device = torch.device("cpu")
        torch.set_num_threads(2)
    return device


def gauss_legendre_1d(
    n_points: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 1D Gauss-Legendre quadrature nodes, weights, and partition cell edges on [-1, 1].

    The partition cells [a_q, b_q] satisfy a_0 = -1, b_q - a_q = w_q, and b_{Q-1} = 1,
    enabling exact piecewise-uniform sampling matching the quadrature measure.

    Returns:
        nodes: (Q,) quadrature nodes in (-1, 1)
        weights: (Q,) positive quadrature weights summing to 2.0
        cell_left: (Q,) left endpoints of contiguous partition cells
        cell_right: (Q,) right endpoints of contiguous partition cells
    """
    nodes_np, weights_np = np.polynomial.legendre.leggauss(int(n_points))
    cum_w = np.cumsum(weights_np)
    cell_right_np = -1.0 + cum_w
    cell_right_np[-1] = 1.0
    cell_left_np = np.empty_like(cell_right_np)
    cell_left_np[0] = -1.0
    cell_left_np[1:] = cell_right_np[:-1]

    nodes = torch.tensor(nodes_np, device=device, dtype=dtype)
    weights = torch.tensor(weights_np, device=device, dtype=dtype)
    cell_left = torch.tensor(cell_left_np, device=device, dtype=dtype)
    cell_right = torch.tensor(cell_right_np, device=device, dtype=dtype)
    return nodes, weights, cell_left, cell_right


def composite_gauss_legendre_1d(
    n_per_panel: int = 28,
    panel_edges: tuple[float, ...] = (-1.0, -0.9992, -0.992, -0.94, -0.78, -0.45, 0.0, 0.45, 0.78, 0.94, 0.992, 0.9992, 1.0),
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute core-and-boundary-graded composite Gauss-Legendre nodes, weights, and cell edges on [-1, 1].

    Clusters panels near u -> +-1 so non-integer power-law factors (1 - u^2)^{kappa - 1}
    and stereographic exponential tails integrate to near machine precision.
    """
    base_n, base_w = np.polynomial.legendre.leggauss(int(n_per_panel))
    nodes_list: list[np.ndarray] = []
    weights_list: list[np.ndarray] = []
    for a_i, b_i in zip(panel_edges[:-1], panel_edges[1:]):
        mid = 0.5 * (float(a_i) + float(b_i))
        half = 0.5 * (float(b_i) - float(a_i))
        nodes_list.append(mid + half * base_n)
        weights_list.append(half * base_w)

    nodes_np = np.concatenate(nodes_list)
    weights_np = np.concatenate(weights_list)
    cum_w = np.cumsum(weights_np)
    cell_right_np = -1.0 + cum_w
    cell_right_np[-1] = 1.0
    cell_left_np = np.empty_like(cell_right_np)
    cell_left_np[0] = -1.0
    cell_left_np[1:] = cell_right_np[:-1]

    nodes = torch.tensor(nodes_np, device=device, dtype=dtype)
    weights = torch.tensor(weights_np, device=device, dtype=dtype)
    cell_left = torch.tensor(cell_left_np, device=device, dtype=dtype)
    cell_right = torch.tensor(cell_right_np, device=device, dtype=dtype)
    return nodes, weights, cell_left, cell_right
