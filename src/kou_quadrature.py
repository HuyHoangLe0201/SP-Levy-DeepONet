"""Asymmetric Kou Double-Exponential Jump-Diffusion PIDE components for Benchmark 2.

Implements:
- Analytical Fourier reference (`analytical_kou_ou_pdf`) & exact-OU Poisson MC (`simulate_kou_ou_sde_mc`)
- Adjoint-exact log jump density & Dual-Defensive Balance-Heuristic MIS (`estimate_kou_nonlocal_mis`)
- Whole-space AsymmetricKouGibbsDeepONet matching unequal right (-eta_+) and left (-eta_-) tails
- Gauge-centered Log-PIDE residual (`compute_kou_log_pide_residual`) & Soft-Penalty Kou PIDE loss
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.compactification import (
    _cap_confining_energy,
    _stable_logaddexp_gated,
    forward_u,
    inverse_x,
    log_abs_det_jacobian_u_wrt_x,
    log_abs_det_jacobian_x_wrt_u,
)
from src.models import BranchEncoding, BranchNet, TrunkNet, _make_mlp
from src.utils import composite_gauss_legendre_1d, gauss_legendre_1d


KOU_PARAM_CENTER = (-1.0, 0.20, 0.50, 0.50, 3.25, 3.25)
KOU_PARAM_SCALE = (0.50, 0.12, 0.45, 0.30, 1.25, 1.25)


@dataclass
class KouOperatorInputs:
    """Operator conditioning inputs for Benchmark 2 Kou Jump-Diffusion.

    params columns (shape B, 6): [a, D, lambda_jump, p_up, eta_plus, eta_minus]
      - OU confining drift f(x) = a * x (a < 0)
      - diffusion D > 0
      - jump rate lambda_jump >= 0
      - upward jump probability p_up in (0, 1)
      - upward / downward exponential tail decay rates eta_plus, eta_minus > 1
    """

    p0_sensors: torch.Tensor
    params: torch.Tensor

    @property
    def a(self) -> torch.Tensor:
        return self.params[:, 0]

    @property
    def D(self) -> torch.Tensor:
        return self.params[:, 1]

    @property
    def lambda_jump(self) -> torch.Tensor:
        return self.params[:, 2]

    @property
    def p_up(self) -> torch.Tensor:
        return self.params[:, 3]

    @property
    def eta_plus(self) -> torch.Tensor:
        return self.params[:, 4]

    @property
    def eta_minus(self) -> torch.Tensor:
        return self.params[:, 5]


def analytical_kou_ou_pdf(
    x_grid: np.ndarray,
    t: float,
    a: float,
    D: float,
    lambda_jump: float,
    p_up: float,
    eta_plus: float,
    eta_minus: float,
    m0: float = 0.0,
    s0: float = 0.6,
) -> np.ndarray:
    """Exact transient PDF of 1D Kou jump-diffusion OU via float64 Fourier inversion.

    SDE: dX_t = a * X_t dt + sqrt(D) dW_t + dJ_t (a < 0, J_t compound Poisson with Kou jumps).
    """
    x_arr = np.asarray(x_grid, dtype=np.float64)
    if t <= 0.0:
        return np.exp(-0.5 * ((x_arr - m0) / s0) ** 2) / (math.sqrt(2.0 * math.pi) * s0)

    k_max = 60.0
    n_k = 4001
    k = np.linspace(0.0, k_max, n_k, dtype=np.float64)
    exp_at = math.exp(a * t)
    var_diff = (D / (2.0 * abs(a))) * (1.0 - math.exp(2.0 * a * t)) if abs(a) > 1e-12 else D * t
    var_tot = (exp_at * s0) ** 2 + var_diff

    # Characteristic function of IC + Gaussian diffusion
    log_cf = 1j * k * (exp_at * m0) - 0.5 * (k ** 2) * var_tot

    # Time integral int_0^t psi_Kou(k * exp(a * s)) ds via 64-node GL quadrature
    if lambda_jump > 0.0:
        gl_n, gl_w = np.polynomial.legendre.leggauss(64)
        s_nodes = 0.5 * t * (gl_n + 1.0)
        s_weights = 0.5 * t * gl_w
        q = np.outer(k, np.exp(a * s_nodes))  # (n_k, 64)
        psi_q = lambda_jump * (
            p_up * (eta_plus / (eta_plus - 1j * q))
            + (1.0 - p_up) * (eta_minus / (eta_minus + 1j * q))
            - 1.0
        )
        log_cf = log_cf + (psi_q @ s_weights)

    cf = np.exp(log_cf)
    integrand = np.real(cf[None, :] * np.exp(-1j * np.outer(x_arr, k))) / math.pi
    pdf = np.trapezoid(integrand, k, axis=1)
    return np.maximum(pdf, 0.0)


def simulate_kou_ou_sde_mc(
    x0: np.ndarray,
    a: float,
    D: float,
    lambda_jump: float,
    p_up: float,
    eta_plus: float,
    eta_minus: float,
    t_final: float,
    seed: int = 42,
    chunk_size: int = 50_000,
) -> np.ndarray:
    """Exact OU + compound Poisson Kou SDE simulation (zero discretization error)."""
    rng = np.random.default_rng(seed)
    x0_arr = np.asarray(x0, dtype=np.float64)
    n_total = x0_arr.shape[0]
    out = np.empty_like(x0_arr)

    exp_at = math.exp(a * t_final)
    std_diff = math.sqrt((D / (2.0 * abs(a))) * (1.0 - math.exp(2.0 * a * t_final))) if abs(a) > 1e-12 else math.sqrt(D * t_final)

    for start in range(0, n_total, chunk_size):
        end = min(n_total, start + chunk_size)
        n_c = end - start
        xc = exp_at * x0_arr[start:end] + std_diff * rng.standard_normal(n_c)
        if lambda_jump > 0.0 and t_final > 0.0:
            n_jumps = rng.poisson(lambda_jump * t_final, size=n_c)
            max_j = int(n_jumps.max()) if n_c > 0 else 0
            if max_j > 0:
                idx = np.arange(max_j)[None, :]
                active = idx < n_jumps[:, None]
                u_arr = rng.random((n_c, max_j)) * t_final
                decay = np.exp(a * (t_final - u_arr))
                is_up = rng.random((n_c, max_j)) < p_up
                e_mag = rng.exponential(1.0, size=(n_c, max_j))
                jump_sizes = np.where(is_up, e_mag / eta_plus, -e_mag / eta_minus)
                xc = xc + np.sum(np.where(active, decay * jump_sizes, 0.0), axis=1)
        out[start:end] = xc
    return out


def log_kou_jump_density(
    y: torch.Tensor,
    p_up: torch.Tensor,
    eta_plus: torch.Tensor,
    eta_minus: torch.Tensor,
) -> torch.Tensor:
    """Exact log-PDF of asymmetric Kou double-exponential jump density nu_tilde(y)."""
    p_u = p_up.clamp(1e-4, 1.0 - 1e-4)
    log_pos = torch.log(p_u * eta_plus) - eta_plus * y.clamp_min(0.0)
    log_neg = torch.log((1.0 - p_u) * eta_minus) + eta_minus * y.clamp_max(0.0)
    return torch.where(y >= 0.0, log_pos, log_neg)


def _sample_kou_jumps(
    shape_prefix: tuple[int, ...],
    n_samples: int,
    p_up: torch.Tensor,
    eta_plus: torch.Tensor,
    eta_minus: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Stratified exact inverse-CDF samples from Kou jump density nu_tilde(y)."""
    u_base = torch.arange(n_samples, device=device, dtype=dtype)
    jitter = torch.rand(*shape_prefix, n_samples, device=device, dtype=dtype)
    tiny = 1e-12 if dtype == torch.float64 else 1e-6
    u = ((u_base + jitter) / float(n_samples)).clamp(tiny, 1.0 - tiny)
    B = p_up.shape[0]
    view_shape = (B, *([1] * max(0, len(shape_prefix) - 1)), 1)
    p_u = p_up.reshape(B).view(view_shape).clamp(1e-4, 1.0 - 1e-4)
    ep = eta_plus.reshape(B).view(view_shape)
    em = eta_minus.reshape(B).view(view_shape)
    s_pos = (u / p_u).clamp(tiny, 1.0 - tiny)
    s_neg = ((u - p_u) / (1.0 - p_u)).clamp(tiny, 1.0 - tiny)
    y_pos = -torch.log1p(-s_pos) / ep
    y_neg = torch.log1p(-s_neg) / em
    return torch.where(u < p_u, y_pos, y_neg).unsqueeze(-1)


def _kou_mis_from_evals(
    x: torch.Tensor,
    log_px: torch.Tensor,
    lambda_jump: torch.Tensor,
    p_up: torch.Tensor,
    eta_plus: torch.Tensor,
    eta_minus: torch.Tensor,
    y_loc: torch.Tensor,
    log_p_loc: torch.Tensor,
    log_prop_loc: torch.Tensor,
    bulk_z: torch.Tensor,
    log_bulk_proposal_z: torch.Tensor,
    log_p_bulk_z: torch.Tensor,
    omega: float,
) -> torch.Tensor:
    """Evaluate Balance-Heuristic Kou MIS estimator from pre-computed log-densities."""
    lam = lambda_jump.clamp_min(0.0)
    log_lam = torch.log(lam.clamp_min(1e-30))
    log_nu_loc = log_kou_jump_density(y_loc, p_up.unsqueeze(-2), eta_plus.unsqueeze(-2), eta_minus.unsqueeze(-2))
    log_q_loc = torch.logaddexp(math.log(1.0 - omega) + log_nu_loc, math.log(omega) + log_prop_loc)
    log_w_loc = log_lam.unsqueeze(-2) + log_p_loc - log_px.unsqueeze(-2) + log_nu_loc - log_q_loc
    contrib_loc = (1.0 - omega) * torch.exp(log_w_loc.clamp_max(40.0)).mean(dim=-2)

    y_bulk = x.unsqueeze(-2) - bulk_z.unsqueeze(2)
    log_nu_bulk = log_kou_jump_density(y_bulk, p_up.unsqueeze(-2), eta_plus.unsqueeze(-2), eta_minus.unsqueeze(-2))
    log_q_bulk = torch.logaddexp(math.log(1.0 - omega) + log_nu_bulk, math.log(omega) + log_bulk_proposal_z.unsqueeze(2))
    log_w_bulk = log_lam.unsqueeze(-2) + log_p_bulk_z.unsqueeze(2) - log_px.unsqueeze(-2) + log_nu_bulk - log_q_bulk
    contrib_bulk = omega * torch.exp(log_w_bulk.clamp_max(40.0)).mean(dim=-2)

    is_active = (lam > 0.0).to(x.dtype)
    return is_active * (contrib_loc + contrib_bulk - lam)


def estimate_kou_nonlocal_mis(
    log_p_fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    log_px: torch.Tensor,
    lambda_jump: torch.Tensor,
    p_up: torch.Tensor,
    eta_plus: torch.Tensor,
    eta_minus: torch.Tensor,
    bulk_z: torch.Tensor,
    log_bulk_proposal_z: torch.Tensor,
    log_p_bulk_z: torch.Tensor,
    n_local: int = 12,
    omega: float = 0.5,
    log_bulk_proposal_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Adjoint-exact Dual-Defensive Balance-Heuristic MIS for asymmetric Kou jumps.

    Estimates int (p(x - y, t) / p(x, t) - 1) * lam * nu_tilde(y) dy
            = lam * int (p(z, t) / p(x, t)) * nu_tilde(x - z) dz - lam.
    """
    y_loc = _sample_kou_jumps(x.shape[:-1], n_local, p_up, eta_plus, eta_minus, x.device, x.dtype)
    z_loc = x.unsqueeze(-2) - y_loc
    log_p_loc = log_p_fn(z_loc)
    log_prop_loc = log_bulk_proposal_fn(z_loc).detach() if log_bulk_proposal_fn is not None else log_p_loc.detach()
    return _kou_mis_from_evals(
        x=x,
        log_px=log_px,
        lambda_jump=lambda_jump,
        p_up=p_up,
        eta_plus=eta_plus,
        eta_minus=eta_minus,
        y_loc=y_loc,
        log_p_loc=log_p_loc,
        log_prop_loc=log_prop_loc,
        bulk_z=bulk_z,
        log_bulk_proposal_z=log_bulk_proposal_z,
        log_p_bulk_z=log_p_bulk_z,
        omega=omega,
    )


def log_kou_tail_envelope(
    x: torch.Tensor,
    beta_conf: torch.Tensor,
    pi_plus: torch.Tensor,
    pi_minus: torch.Tensor,
    eta_plus: torch.Tensor,
    eta_minus: torch.Tensor,
    mu: torch.Tensor | float = 0.0,
    ell: float = 2.0,
    delta: float = 0.25,
    beta_plus: torch.Tensor | float = 1.0,
    beta_minus: torch.Tensor | float = 1.0,
    delta_pow: float = 0.65,
) -> torch.Tensor:
    """Smooth C^infty asymmetric Kou tail envelope with Gamma-Esscher power-exponential wings."""
    d = x - mu
    r_sq = (d * d) / (ell * ell)
    log_light = -_cap_confining_energy(beta_conf * r_sq)

    sq = torch.sqrt(delta * delta + d * d)
    d_pos = 0.5 * (sq + d - delta)
    d_neg = 0.5 * (sq - d - delta)
    pow_scale = 0.5 * torch.log((delta_pow * delta_pow + d * d) / (ell * ell))
    log_phi_pos = -(eta_plus * d_pos + (eta_minus + 2.0) * d_neg).clamp_max(450.0) + (beta_plus - 1.0) * pow_scale
    log_phi_neg = -(eta_minus * d_neg + (eta_plus + 2.0) * d_pos).clamp_max(450.0) + (beta_minus - 1.0) * pow_scale

    e1 = _stable_logaddexp_gated(log_light, log_phi_pos, pi_plus)
    return _stable_logaddexp_gated(e1, log_phi_neg, pi_minus)


def log_kou_pullback_envelope_and_jacobian(
    u: torch.Tensor,
    beta_conf: torch.Tensor,
    pi_plus: torch.Tensor,
    pi_minus: torch.Tensor,
    eta_plus: torch.Tensor,
    eta_minus: torch.Tensor,
    ell: float = 2.0,
    delta: float = 0.25,
    beta_plus: torch.Tensor | float = 1.0,
    beta_minus: torch.Tensor | float = 1.0,
    delta_pow: float = 0.65,
) -> torch.Tensor:
    """Smooth bounded pullback integrand log(E_Kou(x(u)) * |dx/du|) on u in [-1, 1]."""
    u_sq = (u * u).sum(dim=-1, keepdim=True)
    one_minus_s = (1.0 - u_sq).clamp_min(1e-12)
    r_sq_safe = (u_sq / (one_minus_s * one_minus_s)).clamp_max(1e6)
    d_safe = (ell * u / one_minus_s).clamp(-1e3, 1e3)
    log_jac = math.log(ell) + torch.log1p(u_sq) - 2.0 * torch.log(one_minus_s)

    log_light_j = -_cap_confining_energy(beta_conf * r_sq_safe) + log_jac
    sq = torch.sqrt(delta * delta + d_safe * d_safe)
    d_pos = 0.5 * (sq + d_safe - delta)
    d_neg = 0.5 * (sq - d_safe - delta)
    pow_scale = 0.5 * torch.log((delta_pow * delta_pow + d_safe * d_safe) / (ell * ell))
    log_phi_pos_j = -(eta_plus * d_pos + (eta_minus + 2.0) * d_neg).clamp_max(450.0) + (beta_plus - 1.0) * pow_scale + log_jac
    log_phi_neg_j = -(eta_minus * d_neg + (eta_plus + 2.0) * d_pos).clamp_max(450.0) + (beta_minus - 1.0) * pow_scale + log_jac

    e1 = _stable_logaddexp_gated(log_light_j, log_phi_pos_j, pi_plus)
    return _stable_logaddexp_gated(e1, log_phi_neg_j, pi_minus)


class AsymmetricKouGibbsDeepONet(nn.Module):
    """Whole-space Stereographic Tail-Matched Gibbs-DeepONet for Asymmetric Kou PIDE."""

    def __init__(
        self,
        num_sensors: int = 64,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim: int = 48,
        fourier_features: int = 16,
        activation: str = "silu",
        ell: float = 2.0,
        t_max: float = 1.5,
        n_quadrature: int = 128,
    ) -> None:
        super().__init__()
        branch_hidden_dims = branch_hidden_dims or [80, 80]
        trunk_hidden_dims = trunk_hidden_dims or [80, 80]
        self.ell = float(ell)
        self.t_max = float(t_max)
        self.latent_dim = int(latent_dim)

        self.branch = BranchNet(
            num_sensors=num_sensors,
            num_params=6,
            hidden_dims=branch_hidden_dims,
            latent_dim=latent_dim,
            activation=activation,
            param_center=KOU_PARAM_CENTER,
            param_scale=KOU_PARAM_SCALE,
        )
        self.trunk = TrunkNet(
            coord_dim=1,
            hidden_dims=trunk_hidden_dims,
            latent_dim=latent_dim,
            fourier_features=fourier_features,
            t_max=t_max,
            activation=activation,
            fourier_scale=0.5,
        )
        self.out_scale = nn.Parameter(torch.tensor(1.0))
        self.time_fusion = _make_mlp(2 * latent_dim + 6 + 1, [latent_dim], latent_dim, activation=activation)
        with torch.no_grad():
            nn.init.zeros_(self.time_fusion[-1].weight)
            nn.init.zeros_(self.time_fusion[-1].bias)
        self.ic_beta_head = _make_mlp(latent_dim, [32], 2, activation=activation)
        self.tail_head = _make_mlp(latent_dim + 7, [64, 32], 4, activation=activation)

        nodes, weights, c_left, c_right = composite_gauss_legendre_1d(
            n_per_panel=28 if int(n_quadrature) >= 128 else 16,
            dtype=torch.float64,
        )
        self.register_buffer("gl_nodes", nodes, persistent=False)
        self.register_buffer("gl_weights", weights, persistent=False)
        self.register_buffer("gl_cell_left", c_left, persistent=False)
        self.register_buffer("gl_cell_right", c_right, persistent=False)

    def _combine_fast(self, enc: BranchEncoding, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Causal time-parameter fusion g(t) = 1 - exp(-3.5 t): g(0)=0 exact IC, g(0.5)=0.826."""
        n_mid = t.ndim - 2
        B = enc.b_p0.shape[0]
        target_prefix = t.shape[:-1]
        b_p0_exp = enc.b_p0.view(B, *([1] * n_mid), enc.b_p0.shape[-1]).expand(*target_prefix, self.latent_dim)
        b_param_exp = enc.b_param.view(B, *([1] * n_mid), enc.b_param.shape[-1]).expand(*target_prefix, self.latent_dim)
        p_norm_exp = enc.p_norm.view(B, *([1] * n_mid), enc.p_norm.shape[-1]).expand(*target_prefix, 6)
        t_pos = t.clamp_min(0.0)
        t_norm = 2.0 * (t_pos / self.t_max) - 1.0
        g = 1.0 - torch.exp(-3.5 * t_pos)
        delta_b = self.time_fusion(torch.cat([b_p0_exp, b_param_exp, p_norm_exp, t_norm], dim=-1))
        b_eff = b_p0_exp + g * (b_param_exp + b_p0_exp * b_param_exp + delta_b)
        p_norm_g = g * p_norm_exp
        return b_eff, p_norm_g

    def encode_branch(self, phi: KouOperatorInputs) -> BranchEncoding:
        return self.branch(phi)

    @torch.no_grad()
    def _compute_s_no_gl(self, b_vec: BranchEncoding, t: torch.Tensor) -> torch.Tensor:
        u_gl = self.gl_nodes.to(dtype=t.dtype)
        Q = u_gl.shape[0]
        if t.ndim == 3:
            B, K, _ = t.shape
            return self._s_no(u_gl.view(1, 1, Q, 1).expand(B, K, Q, 1), t.detach().unsqueeze(2).expand(B, K, Q, 1), b_vec).squeeze(-1)
        if t.ndim == 4:
            B, K, M, _ = t.shape
            t_det = t.detach()
            if M == 1 or bool(((t_det - t_det[:, :, :1, :]).abs().max() == 0).item()):
                return self._s_no(u_gl.view(1, 1, Q, 1).expand(B, K, Q, 1), t_det[:, :, 0, :].unsqueeze(2).expand(B, K, Q, 1), b_vec).squeeze(-1).unsqueeze(2).expand(B, K, M, Q)
            return self._s_no(u_gl.view(1, 1, 1, Q, 1).expand(B, K, M, Q, 1), t_det.unsqueeze(3).expand(B, K, M, Q, 1), b_vec).squeeze(-1)
        B, K, M, N, _ = t.shape
        t_det = t.detach()
        if (M == 1 and N == 1) or bool(((t_det - t_det[:, :, :1, :1, :]).abs().max() == 0).item()):
            return self._s_no(u_gl.view(1, 1, Q, 1).expand(B, K, Q, 1), t_det[:, :, 0, 0, :].unsqueeze(2).expand(B, K, Q, 1), b_vec).squeeze(-1).unsqueeze(2).unsqueeze(3).expand(B, K, M, N, Q)
        return self._s_no(u_gl.view(1, 1, 1, 1, Q, 1).expand(B, K, M, N, Q, 1), t_det.unsqueeze(4).expand(B, K, M, N, Q, 1), b_vec).squeeze(-1)

    def _envelope_params(
        self,
        b_vec: BranchEncoding,
        t: torch.Tensor,
        phi: KouOperatorInputs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._envelope_params_full(b_vec, t, phi)[:6]

    def _envelope_params_full(
        self,
        b_vec: BranchEncoding,
        t: torch.Tensor,
        phi: KouOperatorInputs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = b_vec.b_p0.shape[0]
        t_norm = 2.0 * (t / self.t_max) - 1.0
        b_eff, p_norm_g = self._combine_fast(b_vec, t)
        target_prefix = t.shape[:-1]
        raw = self.tail_head(
            torch.cat(
                [
                    b_eff.expand(*target_prefix, self.latent_dim),
                    p_norm_g.expand(*target_prefix, 6),
                    t_norm,
                ],
                dim=-1,
            )
        )

        t_pos = t.clamp_min(0.0)
        m0_hat = b_vec.m0_hat.view(B, *([1] * (t.ndim - 1)))
        s0_hat = b_vec.s0_hat.view(B, *([1] * (t.ndim - 1)))

        a_conf = (-phi.a).view(B, *([1] * (t.ndim - 1))).clamp(0.2, 3.0)
        D_val = phi.D.view(B, *([1] * (t.ndim - 1))).clamp_min(0.03)
        lam = phi.lambda_jump.view(B, *([1] * (t.ndim - 1))).clamp_min(0.0)
        p_up = phi.p_up.view(B, *([1] * (t.ndim - 1))).clamp(0.05, 0.95)
        ep = phi.eta_plus.view(B, *([1] * (t.ndim - 1))).clamp_min(1.1)
        em = phi.eta_minus.view(B, *([1] * (t.ndim - 1))).clamp_min(1.1)

        exp_at = torch.exp(-a_conf * t_pos)
        exp_2at = torch.exp(-2.0 * a_conf * t_pos)
        w_ou = 1.0 - exp_2at
        levy_mod = lam / (0.1 + lam)
        rate_t = (1.0 - exp_at) / a_conf

        mu = exp_at * m0_hat + w_ou * 0.15 * levy_mod * torch.tanh(raw[..., 3:4])
        var_diff = (exp_2at * (s0_hat * s0_hat) + (D_val / (2.0 * a_conf)) * w_ou).clamp_min(1e-4)
        beta_conf = ((0.5 * (self.ell ** 2) / var_diff) * torch.exp(0.35 * levy_mod * torch.tanh(raw[..., 0:1]))).clamp(0.10, 25.0)

        u_gl = self.gl_nodes.to(dtype=t.dtype)
        w_gl = self.gl_weights.to(dtype=t.dtype)
        s_gl = u_gl * u_gl
        oms_gl = (1.0 - s_gl).clamp_min(1e-12)
        r2_gl = (s_gl / (oms_gl * oms_gl)).clamp_max(1e6)
        ljac_gl = math.log(self.ell) + torch.log1p(s_gl) - 2.0 * torch.log(oms_gl) + torch.log(w_gl)
        ll_gl = -_cap_confining_energy(beta_conf * r2_gl) + ljac_gl
        m_gl = ll_gl.amax(dim=-1, keepdim=True).detach()
        z_core = torch.exp(m_gl) * torch.exp((ll_gl - m_gl).clamp_min(-80.0)).sum(dim=-1, keepdim=True).clamp_min(1e-30)

        # Gamma-Esscher asymmetric Kou wing law with fixed-point normalization 1/(1 - q_kou)
        bp = (lam * p_up / a_conf).clamp_max(3.0)
        bm = (lam * (1.0 - p_up) / a_conf).clamp_max(3.0)
        ess_p = torch.exp((0.5 * (ep * ep) * var_diff).clamp_max(8.0))
        ess_m = torch.exp((0.5 * (em * em) * var_diff).clamp_max(8.0))
        pi0_p = z_core * lam * p_up * rate_t * ess_p * 0.45
        pi0_m = z_core * lam * (1.0 - p_up) * rate_t * ess_m * 0.45

        u_gl_col = u_gl.unsqueeze(-1)
        env0_gl = log_kou_pullback_envelope_and_jacobian(
            u_gl_col, beta_conf.unsqueeze(-1), pi0_p.unsqueeze(-1), pi0_m.unsqueeze(-1),
            ep.unsqueeze(-1), em.unsqueeze(-1), ell=self.ell,
            beta_plus=bp.unsqueeze(-1), beta_minus=bm.unsqueeze(-1),
        ).squeeze(-1) + torch.log(w_gl)
        m_e0 = env0_gl.amax(dim=-1, keepdim=True).detach()
        z_env0 = torch.exp(m_e0) * torch.exp((env0_gl - m_e0).clamp_min(-80.0)).sum(dim=-1, keepdim=True).clamp_min(1e-30)
        q_kou = ((z_env0 - z_core) / z_core).clamp(0.0, 0.75)

        pi_plus = (pi0_p / (1.0 - q_kou)) * torch.exp(0.75 * torch.tanh(raw[..., 1:2]))
        pi_minus = (pi0_m / (1.0 - q_kou)) * torch.exp(0.75 * torch.tanh(raw[..., 2:3]))
        return beta_conf, pi_plus, pi_minus, ep, em, mu, bp, bm

    def _s_no(
        self,
        u: torch.Tensor,
        t: torch.Tensor,
        b_vec: BranchEncoding,
        b_eff_pre: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if u.ndim == 5 and (not u.requires_grad) and (not t.requires_grad):
            t0_slice = t[:, :, :1, :1, :]
            tau_zero = self.trunk(torch.zeros_like(t0_slice), t0_slice)
        else:
            tau_zero = self.trunk(torch.zeros_like(u), t)
        tau = 2.0 * (self.trunk(u, t) - tau_zero)
        if b_eff_pre is None:
            b_eff, _ = self._combine_fast(b_vec, t)
        else:
            b_eff = b_eff_pre
        raw_dot = self.out_scale * (b_eff * tau).sum(dim=-1, keepdim=True) / math.sqrt(self.latent_dim)
        u_sq = (u * u).sum(dim=-1, keepdim=True)
        one_minus_u_sq = (1.0 - u_sq).clamp_min(0.0)
        return (one_minus_u_sq ** 4) * (15.0 * torch.tanh(raw_dot / 15.0))

    def raw_log_density(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        phi: KouOperatorInputs,
        b_vec: BranchEncoding | None = None,
        env_params: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        if b_vec is None:
            b_vec = self.encode_branch(phi)
        if env_params is None:
            beta_conf, pi_plus, pi_minus, ep, em, mu, bp, bm = self._envelope_params_full(b_vec, t, phi)
        elif len(env_params) == 6:
            beta_conf, pi_plus, pi_minus, ep, em, mu = env_params
            bp, bm = 1.0, 1.0
        else:
            beta_conf, pi_plus, pi_minus, ep, em, mu, bp, bm = env_params
        u = forward_u(x, mu=mu, ell=self.ell)
        s_no = self._s_no(u, t, b_vec)
        env = log_kou_tail_envelope(x, beta_conf, pi_plus, pi_minus, ep, em, mu=mu, ell=self.ell, beta_plus=bp, beta_minus=bm)
        return s_no + env

    def compute_log_z_and_weights(
        self,
        t_slice: torch.Tensor,
        phi: KouOperatorInputs,
        b_vec: BranchEncoding | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if b_vec is None:
            b_vec = self.encode_branch(phi)
        B, K, _ = t_slice.shape
        Q = self.gl_nodes.shape[0]
        dtype = t_slice.dtype

        u_q = self.gl_nodes.to(dtype=dtype).view(1, 1, Q, 1).expand(B, K, Q, 1)
        t_q = t_slice.unsqueeze(2).expand(B, K, Q, 1)
        u_q64 = self.gl_nodes.view(1, 1, Q, 1).expand(B, K, Q, 1)
        w_q64 = self.gl_weights.view(1, 1, Q, 1)

        b_eff_k, _ = self._combine_fast(b_vec, t_slice)
        s_no_q = self._s_no(u_q, t_q, b_vec, b_eff_pre=b_eff_k.unsqueeze(2))
        beta_conf, pi_plus, pi_minus, ep, em, _, bp, bm = self._envelope_params_full(b_vec, t_slice.unsqueeze(2), phi)
        env_jac_q64 = log_kou_pullback_envelope_and_jacobian(
            u_q64,
            beta_conf.to(torch.float64),
            pi_plus.to(torch.float64),
            pi_minus.to(torch.float64),
            ep.to(torch.float64),
            em.to(torch.float64),
            ell=self.ell,
            beta_plus=bp.to(torch.float64),
            beta_minus=bm.to(torch.float64),
        )
        log_weighted_q64 = s_no_q.to(torch.float64) + env_jac_q64 + torch.log(w_q64)
        m_z64 = log_weighted_q64.amax(dim=2, keepdim=True).detach()
        log_z64 = m_z64.squeeze(2) + torch.log(torch.exp((log_weighted_q64 - m_z64).clamp_min(-120.0)).sum(dim=2).clamp_min(1e-300))
        log_z = log_z64.to(dtype=dtype)
        cell_probs = torch.softmax((log_weighted_q64 - m_z64).squeeze(-1), dim=-1).to(dtype=dtype)
        return log_z, cell_probs

    def log_prob(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        phi: KouOperatorInputs,
        b_vec: BranchEncoding | None = None,
        log_z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if b_vec is None:
            b_vec = self.encode_branch(phi)
        if log_z is None:
            if t.ndim == 4:
                t_slice = t[:, :, 0, :]
            elif t.ndim == 5:
                t_slice = t[:, :, 0, 0, :]
            elif t.ndim == 2:
                t_slice = t.unsqueeze(1)
            else:
                t_slice = t
            log_z, _ = self.compute_log_z_and_weights(t_slice, phi, b_vec=b_vec)

        t_for_eval = t
        env_params = None
        if t.ndim == 3 and x.ndim in (4, 5):
            bp_c, pp, pm, ep, em, mup, bp_w, bm_w = self._envelope_params_full(b_vec, t, phi)
            env_params = tuple(
                v.view(*v.shape[:-1], *([1] * (x.ndim - v.ndim)), 1)
                for v in (bp_c, pp, pm, ep, em, mup, bp_w, bm_w)
            )
        if x.ndim == 4 and t.ndim == 3:
            t_for_eval = t.unsqueeze(2).expand_as(x)
        elif x.ndim == 5 and t.ndim == 3:
            t_for_eval = t.unsqueeze(2).unsqueeze(3).expand_as(x)
        elif x.ndim == 5 and t.ndim == 4:
            t_for_eval = t.unsqueeze(3).expand_as(x)

        s_raw = self.raw_log_density(x, t_for_eval, phi, b_vec=b_vec, env_params=env_params)
        log_z_exp = log_z.view(log_z.shape[:-1] + (1,) * (s_raw.ndim - log_z.ndim) + (1,)) if log_z.ndim < s_raw.ndim else log_z
        return s_raw - log_z_exp

    def prob(self, x: torch.Tensor, t: torch.Tensor, phi: KouOperatorInputs) -> torch.Tensor:
        return torch.exp(self.log_prob(x, t, phi))

    @torch.no_grad()
    def sample_bulk_proposal(
        self,
        cell_probs: torch.Tensor,
        n_samples: int,
        mu: torch.Tensor | float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        B, K, Q = cell_probs.shape
        dtype = cell_probs.dtype
        probs_det = cell_probs.detach().clamp_min(1e-30)
        probs_det = probs_det / probs_det.sum(dim=-1, keepdim=True)
        q_idx = torch.multinomial(probs_det.reshape(B * K, Q), n_samples, replacement=True).view(B, K, n_samples)
        c_left = self.gl_cell_left.to(dtype=dtype)
        c_right = self.gl_cell_right.to(dtype=dtype)
        w_gl = self.gl_weights.to(dtype=dtype)

        left, right = c_left[q_idx], c_right[q_idx]
        u_draw = (left + torch.rand_like(left) * (right - left)).clamp(-1.0 + 1e-6, 1.0 - 1e-6).unsqueeze(-1)
        mu_det = mu.detach().to(dtype=dtype) if isinstance(mu, torch.Tensor) else None
        mu_draw: torch.Tensor | float = mu_det.view(B, K, 1, 1) if mu_det is not None else float(mu)
        bulk_z = inverse_x(u_draw, mu=mu_draw, ell=self.ell)

        def eval_log_pdf_fn(z: torch.Tensor) -> torch.Tensor:
            mu_z: torch.Tensor | float = mu_det.view(B, K, *([1] * (z.ndim - 3)), 1) if mu_det is not None else mu_draw
            u_z = forward_u(z, mu=mu_z, ell=self.ell).squeeze(-1)
            flat_u = u_z.reshape(B, K, -1).contiguous()
            idx = torch.searchsorted(c_right[:-1], flat_u, right=False).clamp(0, Q - 1)
            p_q = torch.gather(probs_det, dim=-1, index=idx)
            w_q = w_gl[idx]
            log_pu = (torch.log(p_q.clamp_min(1e-30)) - torch.log(w_q)).view(u_z.shape).unsqueeze(-1)
            return log_pu + log_abs_det_jacobian_u_wrt_x(z, mu=mu_z, ell=self.ell)

        return bulk_z, eval_log_pdf_fn(bulk_z), eval_log_pdf_fn


def compute_kou_log_pide_residual(
    model: Any,
    x: torch.Tensor,
    t_slice: torch.Tensor,
    phi: KouOperatorInputs,
    n_local: int = 12,
    n_bulk: int = 24,
    omega: float = 0.5,
    gauge_centering: bool = True,
    return_twin: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Gauge-invariant relative Log-PIDE residual for asymmetric Kou jump-diffusion OU."""
    x_req = x if x.requires_grad else x.detach().requires_grad_(True)
    t_req = t_slice if t_slice.requires_grad else t_slice.detach().requires_grad_(True)

    b_vec = model.encode_branch(phi)
    log_z, cell_probs = model.compute_log_z_and_weights(t_req, phi, b_vec=b_vec)

    t_exp = t_req.unsqueeze(2).expand_as(x_req)
    s_raw = model.raw_log_density(x_req, t_exp, phi, b_vec=b_vec)
    log_px = s_raw - log_z.unsqueeze(2)

    ds_dt = torch.autograd.grad(s_raw.sum(), t_exp, create_graph=True)[0]
    if gauge_centering and log_z.requires_grad:
        d_log_z_dt = torch.autograd.grad(log_z.sum(), t_req, create_graph=True)[0]
        dt_ell = ds_dt - d_log_z_dt.unsqueeze(2)
    else:
        dt_ell = ds_dt

    d_ell_dx = torch.autograd.grad(s_raw.sum(), x_req, create_graph=True)[0]
    d2_ell_dx2 = torch.autograd.grad(d_ell_dx.sum(), x_req, create_graph=True)[0]

    a = phi.a.view(-1, 1, 1, 1)
    D = phi.D.view(-1, 1, 1, 1)
    lam = phi.lambda_jump.view(-1, 1, 1, 1)
    p_up = phi.p_up.view(-1, 1, 1, 1)
    ep = phi.eta_plus.view(-1, 1, 1, 1)
    em = phi.eta_minus.view(-1, 1, 1, 1)

    drift = a * x_req
    local_res = dt_ell + a + drift * d_ell_dx - 0.5 * D * (d2_ell_dx2 + d_ell_dx * d_ell_dx)

    aux: dict[str, torch.Tensor] = {"log_z": log_z, "cell_probs": cell_probs, "dt_log_p": dt_ell, "log_px": log_px}
    if bool((lam > 0.0).any().item()):
        t_det = t_req.detach()
        x_det = x_req.detach()
        log_z_det, cell_probs_det = model.compute_log_z_and_weights(t_det, phi, b_vec=b_vec)
        log_px_nl = model.raw_log_density(x_det, t_det.unsqueeze(2).expand_as(x_det), phi, b_vec=b_vec) - log_z_det.unsqueeze(2)
        mu_nl: torch.Tensor | float = 0.0
        if isinstance(model, AsymmetricKouGibbsDeepONet):
            _, _, _, _, _, mu_nl = model._envelope_params(b_vec, t_det, phi)

        def log_p_loc_fn(z_loc: torch.Tensor) -> torch.Tensor:
            return model.log_prob(z_loc, t_det, phi, b_vec=b_vec, log_z=log_z_det)

        if return_twin:
            y_loc_1 = _sample_kou_jumps(x_det.shape[:-1], n_local, p_up, ep, em, x_det.device, x_det.dtype)
            y_loc_2 = _sample_kou_jumps(x_det.shape[:-1], n_local, p_up, ep, em, x_det.device, x_det.dtype)
            z_loc_both = torch.cat([x_det.unsqueeze(-2) - y_loc_1, x_det.unsqueeze(-2) - y_loc_2], dim=-2)
            log_p_loc_1, log_p_loc_2 = torch.chunk(log_p_loc_fn(z_loc_both), 2, dim=-2)

            bulk_z_1, log_bulk_prop_1, eval_bulk_log_pdf_fn = model.sample_bulk_proposal(cell_probs_det, n_bulk, mu=mu_nl)
            bulk_z_2, log_bulk_prop_2, _ = model.sample_bulk_proposal(cell_probs_det, n_bulk, mu=mu_nl)
            bulk_z_both = torch.cat([bulk_z_1, bulk_z_2], dim=-2)
            log_p_bulk_1, log_p_bulk_2 = torch.chunk(
                model.log_prob(bulk_z_both, t_det, phi, b_vec=b_vec, log_z=log_z_det), 2, dim=-2
            )
            log_prop_loc_1, log_prop_loc_2 = torch.chunk(eval_bulk_log_pdf_fn(z_loc_both).detach(), 2, dim=-2)

            nl_1 = _kou_mis_from_evals(
                x_det, log_px_nl, lam, p_up, ep, em, y_loc_1, log_p_loc_1, log_prop_loc_1,
                bulk_z_1, log_bulk_prop_1, log_p_bulk_1, omega,
            )
            nl_2 = _kou_mis_from_evals(
                x_det, log_px_nl, lam, p_up, ep, em, y_loc_2, log_p_loc_2, log_prop_loc_2,
                bulk_z_2, log_bulk_prop_2, log_p_bulk_2, omega,
            )
            res_1 = local_res - nl_1
            res_2 = local_res - nl_2
            res = 0.5 * (res_1 + res_2)
            aux["res_1"] = res_1
            aux["res_2"] = res_2
        else:
            bulk_z, log_bulk_prop_z, eval_bulk_log_pdf_fn = model.sample_bulk_proposal(cell_probs_det, n_bulk, mu=mu_nl)
            log_p_bulk_z = model.log_prob(bulk_z, t_det, phi, b_vec=b_vec, log_z=log_z_det)
            nl_ratio = estimate_kou_nonlocal_mis(
                log_p_fn=log_p_loc_fn,
                x=x_det,
                log_px=log_px_nl,
                lambda_jump=lam,
                p_up=p_up,
                eta_plus=ep,
                eta_minus=em,
                bulk_z=bulk_z,
                log_bulk_proposal_z=log_bulk_prop_z,
                log_p_bulk_z=log_p_bulk_z,
                n_local=n_local,
                omega=omega,
                log_bulk_proposal_fn=eval_bulk_log_pdf_fn,
            )
            res = local_res - nl_ratio
    else:
        res = local_res
        if return_twin:
            aux["res_1"] = local_res
            aux["res_2"] = local_res

    return res, aux


def compute_kou_soft_penalty_loss(
    model: Any,
    x: torch.Tensor,
    t_slice: torch.Tensor,
    phi: KouOperatorInputs,
    x_ic: torch.Tensor,
    p0_ic: torch.Tensor,
    n_local: int = 12,
    mass_domain: float = 12.0,
    lambda_ic: float = 20.0,
    lambda_pos: float = 15.0,
    lambda_mass: float = 15.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Soft-penalty PI-DeepONet loss for Benchmark 2 Kou Jump-Diffusion PIDE."""
    x_req = x if x.requires_grad else x.detach().requires_grad_(True)
    t_req = t_slice if t_slice.requires_grad else t_slice.detach().requires_grad_(True)

    b_vec = model.encode_branch(phi)
    t_exp = t_req.unsqueeze(2).expand_as(x_req)
    p_x = model(x_req, t_exp, phi, b_vec=b_vec)

    dp_dt = torch.autograd.grad(p_x.sum(), t_exp, create_graph=True)[0]
    dp_dx = torch.autograd.grad(p_x.sum(), x_req, create_graph=True)[0]
    d2p_dx2 = torch.autograd.grad(dp_dx.sum(), x_req, create_graph=True)[0]

    a = phi.a.view(-1, 1, 1, 1)
    D = phi.D.view(-1, 1, 1, 1)
    lam = phi.lambda_jump.view(-1, 1, 1, 1)
    p_up = phi.p_up.view(-1, 1, 1, 1)
    ep = phi.eta_plus.view(-1, 1, 1, 1)
    em = phi.eta_minus.view(-1, 1, 1, 1)

    local_res = dp_dt + a * p_x + (a * x_req) * dp_dx - 0.5 * D * d2p_dx2
    if bool((lam > 0.0).any().item()):
        y_loc = _sample_kou_jumps(x_req.shape[:-1], n_local, p_up, ep, em, x_req.device, x_req.dtype)
        z_loc = x_req.unsqueeze(-2) - y_loc
        t_z = t_exp.unsqueeze(-2).expand_as(z_loc)
        p_z = model(z_loc, t_z, phi, b_vec=b_vec)
        nl_int = lam * (p_z - p_x.unsqueeze(-2)).mean(dim=-2)
        res = local_res - nl_int
    else:
        res = local_res

    loss_pde = res.pow(2).mean()
    B = x_ic.shape[0]
    t0 = torch.zeros(B, x_ic.shape[1], 1, device=x_ic.device, dtype=x_ic.dtype)
    loss_ic = (model(x_ic, t0, phi, b_vec=b_vec) - p0_ic).pow(2).mean()
    loss_pos = F.relu(-p_x).pow(2).mean()

    nodes, weights, _, _ = gauss_legendre_1d(128, device=x.device, dtype=x.dtype)
    x_m = (nodes * mass_domain).view(1, 1, 128, 1).expand(B, t_req.shape[1], 128, 1)
    t_m = t_req.unsqueeze(2).expand_as(x_m)
    w_m = (weights * mass_domain).view(1, 1, 128, 1)
    loss_mass = ((model(x_m, t_m, phi, b_vec=b_vec) * w_m).sum(dim=2) - 1.0).pow(2).mean()

    total = loss_pde + lambda_ic * loss_ic + lambda_pos * loss_pos + lambda_mass * loss_mass
    return total, {"loss_pde": loss_pde, "loss_ic": loss_ic, "loss_pos": loss_pos, "loss_mass": loss_mass}
