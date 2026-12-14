"""Analytical OU, Float64 Crank-Nicolson Toeplitz PIDE, and CMS Monte Carlo reference solvers."""

from __future__ import annotations

import math

import numpy as np
from scipy import linalg


def exact_stationary_cauchy_ou_pdf(x: np.ndarray, ou_rate: float, lambda_jump: float) -> np.ndarray:
    """Exact stationary PDF for 1D Cauchy OU: dX = -ou_rate*X dt + lambda_jump dL^1."""
    gamma_c = lambda_jump / ou_rate
    return gamma_c / (math.pi * (x * x + gamma_c * gamma_c))


def analytical_ou_pdf(
    x_grid: np.ndarray,
    t: float,
    ou_rate: float,
    D: float,
    alpha: float,
    lambda_jump: float,
    p0_weights: tuple[float, ...] = (1.0,),
    p0_means: tuple[float, ...] = (0.0,),
    p0_stds: tuple[float, ...] = (0.6,),
) -> np.ndarray:
    """Exact Fourier cosine inversion of the 1D alpha-stable OU characteristic function.

    Governing PIDE:
      d_t p = d_x(ou_rate * x * p) + 0.5 * D * d_xx p - lambda_jump * (-Delta)^{alpha/2} p
    with p0(x) = sum_c w_c N(m_c, s_c^2).
    """
    x_arr = np.asarray(x_grid, dtype=np.float64)
    if t <= 0.0:
        pdf = np.zeros_like(x_arr)
        for w_c, m_c, s_c in zip(p0_weights, p0_means, p0_stds):
            pdf += w_c * np.exp(-0.5 * ((x_arr - m_c) / s_c) ** 2) / (math.sqrt(2.0 * math.pi) * s_c)
        return pdf

    e1 = math.exp(-ou_rate * t) if abs(ou_rate) > 1e-12 else 1.0
    if abs(ou_rate) > 1e-12:
        var_w = (D / (2.0 * ou_rate)) * (1.0 - math.exp(-2.0 * ou_rate * t))
        sig_l_alpha = (lambda_jump / (alpha * ou_rate)) * (1.0 - math.exp(-alpha * ou_rate * t))
    else:
        var_w = D * t
        sig_l_alpha = lambda_jump * t

    # Uniform width-1.0 panels over [0, 45] with 24 GL nodes per panel resolve cos(k*x)
    # without aliasing up to |x| <= 25 while phi(k=45) is < 1e-12 for diffusive/Levy regimes.
    edges = np.linspace(0.0, 45.0, 46)
    gl_n, gl_w = np.polynomial.legendre.leggauss(24)
    ks_list = []
    wks_list = []
    for a_p, b_p in zip(edges[:-1], edges[1:]):
        mid = 0.5 * (a_p + b_p)
        half = 0.5 * (b_p - a_p)
        ks_list.append(mid + half * gl_n)
        wks_list.append(half * gl_w)
    k = np.concatenate(ks_list)  # (K,)
    wk = np.concatenate(wks_list)  # (K,)

    phi0 = np.zeros(k.shape, dtype=np.complex128)
    for w_c, m_c, s_c in zip(p0_weights, p0_means, p0_stds):
        phi0 += w_c * np.exp(1j * k * (e1 * m_c) - 0.5 * (k * e1 * s_c) ** 2)

    noise_damp = np.exp(-0.5 * var_w * (k ** 2) - sig_l_alpha * (k ** alpha))
    phi = phi0 * noise_damp  # (K,)

    phase = np.exp(-1j * np.outer(x_arr, k))  # (N_x, K)
    integrand = np.real(phase * phi[None, :])
    pdf = (integrand @ wk) / math.pi
    return np.maximum(pdf, 0.0)


def solve_1d_levy_pide_crank_nicolson(
    p0_fn,
    a: float,
    b: float,
    D: float,
    alpha: float,
    lambda_jump: float,
    t_eval: list[float],
    x_max: float = 20.0,
    nx: int = 801,
    dt: float = 0.002,
) -> tuple[np.ndarray, dict[float, np.ndarray]]:
    """Deterministic float64 Chang-Cooper + Toeplitz jump Crank-Nicolson solver on [-x_max, x_max].

    Conserves discrete probability mass strictly via zero-flux boundaries and a
    symmetric zero-column-sum Markov jump generator for the outer alpha-stable kernel.
    """
    x = np.linspace(-x_max, x_max, nx, dtype=np.float64)
    h = x[1] - x[0]

    # Small-jump analytical Taylor diffusion on |y| <= h/2
    if lambda_jump > 0.0 and alpha < 2.0:
        c1 = math.exp(math.lgamma(1.0 + alpha)) * math.sin(0.5 * math.pi * alpha) / math.pi
        d_small = lambda_jump * (2.0 * c1 / (2.0 - alpha)) * ((0.5 * h) ** (2.0 - alpha))
    else:
        c1 = 0.0
        d_small = 0.0
    if alpha >= 2.0 and lambda_jump > 0.0:
        d_small = 2.0 * lambda_jump
    d_tot = D + d_small

    # Build sparse-like tridiagonal Chang-Cooper operator for drift-diffusion:
    # d_t p = -d_x(f p) + 0.5 * d_tot * d_xx p = -d_x(f p - 0.5 * d_tot * d_x p)
    L_mat = np.zeros((nx, nx), dtype=np.float64)
    half_d = 0.5 * d_tot

    x_mid = 0.5 * (x[:-1] + x[1:])
    f_mid = a * x_mid - b * (x_mid ** 3)
    w = np.clip(f_mid * h / max(half_d, 1e-12), -50.0, 50.0)
    delta = np.where(
        np.abs(w) > 1e-4,
        1.0 / w - 1.0 / np.expm1(w),
        0.5 - w / 12.0,
    )
    c_i = f_mid * (1.0 - delta) + half_d / h  # multiplies p_i in F_{i+1/2}
    c_ip1 = f_mid * delta - half_d / h        # multiplies p_{i+1} in F_{i+1/2}

    # d_t p_i = -(F_{i+1/2} - F_{i-1/2}) / h
    # Contribution of F_{i+1/2} to cell i is -F_{i+1/2}/h, and to cell i+1 is +F_{i+1/2}/h
    idx = np.arange(nx - 1)
    L_mat[idx, idx] -= c_i / h
    L_mat[idx, idx + 1] -= c_ip1 / h
    L_mat[idx + 1, idx] += c_i / h
    L_mat[idx + 1, idx + 1] += c_ip1 / h

    # Symmetric Toeplitz outer jump matrix for |y| > h/2
    if lambda_jump > 0.0 and alpha < 2.0:
        j = np.arange(1, nx, dtype=np.float64)
        k_weights = lambda_jump * (c1 / alpha) * (((j - 0.5) * h) ** (-alpha) - ((j + 0.5) * h) ** (-alpha))
        jump_mat = linalg.toeplitz(np.concatenate([[0.0], k_weights]))
        np.fill_diagonal(jump_mat, -jump_mat.sum(axis=1))
        L_mat += jump_mat

    p = np.asarray(p0_fn(x), dtype=np.float64)
    p = np.maximum(p, 0.0)
    p /= np.trapezoid(p, x)

    t_targets = sorted(set(float(t) for t in t_eval))
    results: dict[float, np.ndarray] = {}
    if 0.0 in t_targets:
        results[0.0] = p.copy()

    t_max = max(t_targets) if t_targets else 0.0
    n_steps = int(math.ceil(t_max / dt)) if t_max > 0.0 else 0
    if n_steps > 0:
        dt_actual = t_max / n_steps
        eye = np.eye(nx, dtype=np.float64)
        lhs = eye - 0.5 * dt_actual * L_mat
        rhs_mat = eye + 0.5 * dt_actual * L_mat
        lu, piv = linalg.lu_factor(lhs)

        target_steps = {
            int(round(t_val / dt_actual)): t_val for t_val in t_targets if t_val > 0.0
        }
        for step in range(1, n_steps + 1):
            p = linalg.lu_solve((lu, piv), rhs_mat @ p)
            if step in target_steps:
                results[target_steps[step]] = np.maximum(p, 0.0)

    return x, results


def simulate_sde_cms_mc(
    x0: np.ndarray,
    a: float,
    b: float,
    D: float,
    alpha: float,
    lambda_jump: float,
    t_final: float,
    dt: float = 0.002,
    seed: int = 42,
) -> np.ndarray:
    """Euler-Maruyama + Chambers-Mallows-Stuck Monte Carlo SDE simulator for independent validation."""
    x_init = np.asarray(x0, dtype=np.float64)
    n_total = x_init.shape[0]
    n_steps = int(round(t_final / dt))
    dt_act = t_final / max(n_steps, 1)
    sqrt_d_dt = math.sqrt(max(D, 0.0) * dt_act)
    jump_scale = (max(lambda_jump, 0.0) * dt_act) ** (1.0 / alpha) if lambda_jump > 0 else 0.0

    chunk_size = 100_000
    n_chunks = max(1, math.ceil(n_total / chunk_size))
    child_seeds = np.random.SeedSequence(seed).spawn(n_chunks)
    out = np.empty_like(x_init)

    for c_idx in range(n_chunks):
        lo = c_idx * chunk_size
        hi = min(n_total, lo + chunk_size)
        x = x_init[lo:hi].copy()
        rng = np.random.default_rng(child_seeds[c_idx])
        for _ in range(n_steps):
            # Tamed Euler step prevents finite-time blow-up when a large alpha-stable jump hits cubic drift
            xc = np.clip(x, -1e6, 1e6)
            drift = a * x - b * (xc * xc * xc)
            x = x + (drift * dt_act) / (1.0 + np.abs(drift) * dt_act)
            if sqrt_d_dt > 0.0:
                x = x + sqrt_d_dt * rng.standard_normal(x.shape)
            if jump_scale > 0.0:
                if abs(alpha - 2.0) < 1e-8:
                    s = math.sqrt(2.0) * rng.standard_normal(x.shape)
                elif abs(alpha - 1.0) < 1e-8:
                    theta = rng.uniform(-0.5 * math.pi, 0.5 * math.pi, size=x.shape)
                    s = np.tan(theta)
                else:
                    theta = rng.uniform(-0.5 * math.pi + 1e-7, 0.5 * math.pi - 1e-7, size=x.shape)
                    w = rng.exponential(1.0, size=x.shape)
                    s = (np.sin(alpha * theta) / (np.cos(theta) ** (1.0 / alpha))) * (
                        (np.cos((1.0 - alpha) * theta) / w) ** ((1.0 - alpha) / alpha)
                    )
                x = x + jump_scale * s
        out[lo:hi] = x
    return out
