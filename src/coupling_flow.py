"""Architecture B: alpha-Conditioned Gaussian-Student-t Mixture Coupling Flow (d >= 2),
d-dimensional Dual-Defensive MIS Quadrature, Exact/Hutchinson Log-PIDE Residual,
and Analytical/Kanter-MC Reference Solvers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import expm

from src.utils import gauss_legendre_1d


@dataclass
class NDOperatorInputs:
    """Batch of d-dimensional operator inputs Phi = (IC(m0, s0), params).

    Args:
        m0: Initial Gaussian mean tensor of shape (B, d).
        s0: Initial Gaussian std tensor of shape (B, d), positive.
        params: Physical parameters [a, c_couple, b_nl, D, alpha, lambda_jump] of shape (B, 6).
    """

    m0: torch.Tensor
    s0: torch.Tensor
    params: torch.Tensor

    @property
    def a(self) -> torch.Tensor:
        return self.params[:, 0]

    @property
    def c_couple(self) -> torch.Tensor:
        return self.params[:, 1]

    @property
    def b_nl(self) -> torch.Tensor:
        return self.params[:, 2]

    @property
    def D(self) -> torch.Tensor:
        return self.params[:, 3]

    @property
    def alpha(self) -> torch.Tensor:
        return self.params[:, 4]

    @property
    def lambda_jump(self) -> torch.Tensor:
        return self.params[:, 5]


# Default parameter standardization matching coupled 4D/6D system ranges:
# a in [0.7, 1.5], c_couple in [0.2, 0.8], b_nl in [0.0, 0.5], D in [0.10, 0.30], alpha in [1.35, 2.0], lam in [0.0, 0.45]
ND_PARAM_CENTER = (1.10, 0.50, 0.00, 0.20, 1.65, 0.25)
ND_PARAM_SCALE = (0.45, 0.35, 0.50, 0.12, 0.35, 0.25)


def _make_mlp(in_dim: int, hidden_dims: list[int], out_dim: int, activation: str = "silu") -> nn.Sequential:
    act_cls: type[nn.Module] = nn.SiLU if activation.lower() == "silu" else nn.Tanh
    layers: list[nn.Module] = []
    cur = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(cur, h))
        layers.append(act_cls())
        cur = h
    layers.append(nn.Linear(cur, out_dim))
    return nn.Sequential(*layers)


def _safe_logaddexp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Float32 2nd/3rd-order safe logaddexp avoiding C++ LogaddexpBackward0 exp(|b-a|>88.7) -> NaN."""
    m = torch.maximum(a, b).detach()
    ea = torch.exp((a - m).clamp_min(-80.0))
    eb = torch.exp((b - m).clamp_min(-80.0))
    return m + torch.log((ea + eb).clamp_min(1e-38))


def _resolve_nd_t_slice(t: torch.Tensor) -> torch.Tensor:
    if t.ndim == 4:
        return t[:, :, 0, :]
    if t.ndim == 5:
        return t[:, :, 0, 0, :]
    if t.ndim == 2:
        return t.unsqueeze(1)
    return t


def _expand_like(tensor_b_k: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
    """Broadcast (B, ..., C) tensor to target_shape[:-1] + (C,)."""
    if tensor_b_k.shape[:-1] == target_shape[:-1]:
        return tensor_b_k
    n_extra = len(target_shape) - tensor_b_k.ndim
    if n_extra <= 0:
        return tensor_b_k
    view_shape = tensor_b_k.shape[:-1] + (1,) * n_extra + (tensor_b_k.shape[-1],)
    return tensor_b_k.view(view_shape).expand(*target_shape[:-1], tensor_b_k.shape[-1])


# ==============================================================================
# d-Dimensional Isotropic Alpha-Stable Constants & Small-Jump Singularity Split
# ==============================================================================

def sphere_surface_area_log(d: int) -> float:
    """Log surface area of the unit sphere S^{d-1} in R^d: log(2 * pi^{d/2} / Gamma(d/2))."""
    return math.log(2.0) + 0.5 * d * math.log(math.pi) - math.lgamma(0.5 * d)


def nd_levy_stable_c(alpha: torch.Tensor, d: int) -> torch.Tensor:
    """Exact isotropic d-D Riesz constant C_{d, alpha} matching Fourier symbol -||xi||^alpha."""
    log_num = alpha * math.log(2.0) + torch.lgamma(0.5 * (d + alpha)) + torch.lgamma(1.0 + 0.5 * alpha)
    log_den = (0.5 * d + 1.0) * math.log(math.pi)
    sin_term = torch.sin(0.5 * math.pi * alpha).clamp_min(0.0)
    return (torch.exp(log_num - log_den) * sin_term).clamp_min(0.0)


def compute_nd_effective_diffusion(
    D: torch.Tensor,
    alpha: torch.Tensor,
    lambda_jump: torch.Tensor,
    eps: float,
    d: int,
) -> torch.Tensor:
    """Compute D_eff = D + sigma_eps^2 cleanly across alpha in (0, 2] without 0/0 at alpha=2.

    Uses Legendre + sinc identity so at d=1 this equals compute_effective_diffusion exactly,
    and as alpha -> 2-, sigma_eps^2 -> 2 * lambda_jump smoothly for every d >= 1
    (matching 0.5 * D_eff * Laplacian = (0.5 * D + lambda_jump) * Laplacian).
    """
    log_pref = (
        alpha * math.log(2.0)
        + torch.lgamma(0.5 * (d + alpha))
        + torch.lgamma(1.0 + 0.5 * alpha)
        - math.lgamma(0.5 * d)
        - math.log(float(d))
    )
    sigma_eps_sq = (
        lambda_jump.clamp_min(0.0)
        * torch.exp(log_pref)
        * torch.sinc(0.5 * (2.0 - alpha))
        * (eps ** (2.0 - alpha))
    )
    return D + sigma_eps_sq


def compute_nd_outer_jump_rate(
    alpha: torch.Tensor,
    lambda_jump: torch.Tensor,
    eps: float,
    d: int,
) -> torch.Tensor:
    """Total outer jump rate Lambda_eps = lambda_jump * int_{||y|| > eps} C_{d,alpha} ||y||^{-(d+alpha)} dy."""
    c_da = nd_levy_stable_c(alpha, d)
    omega_d = math.exp(sphere_surface_area_log(d))
    return (lambda_jump.clamp_min(0.0) * c_da * omega_d / alpha) * (eps ** (-alpha))


def log_nd_normalized_outer_jump_density(
    y: torch.Tensor,
    alpha: torch.Tensor,
    eps: float,
    d: int,
) -> torch.Tensor:
    """Log density of normalized outer jump measure nu_tilde_eps(y) on {||y||_2 > eps}."""
    norm_y = y.norm(dim=-1, keepdim=True).clamp_min(eps)
    log_omega = sphere_surface_area_log(d)
    return torch.log(alpha) + alpha * math.log(eps) - log_omega - (float(d) + alpha) * torch.log(norm_y)


def estimate_nd_nonlocal_mis(
    log_p_fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    log_px: torch.Tensor,
    alpha: torch.Tensor,
    lambda_jump: torch.Tensor,
    eps: float,
    d: int,
    bulk_z: torch.Tensor,
    log_bulk_proposal_z: torch.Tensor,
    log_p_bulk_z: torch.Tensor,
    n_local: int = 16,
    omega: float = 0.5,
    antithetic: bool = True,
    mode: str = "mis",
    log_bulk_proposal_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Estimate I_{nu, >eps}[p](x) / p(x) in R^d via Dual-Defensive MIS, Antithetic, or Naive MC."""
    lambda_eps = compute_nd_outer_jump_rate(alpha, lambda_jump, eps, d)
    is_active = (lambda_eps > 0.0).to(x.dtype)

    if mode == "naive" or not antithetic:
        u = torch.rand(*x.shape[:-1], n_local, device=x.device, dtype=x.dtype).clamp(1e-7, 1.0 - 1e-7)
        alpha_r = alpha if alpha.ndim == u.ndim else alpha.squeeze(-1)
        r = eps * (1.0 - u).pow(-1.0 / alpha_r)
        g_dir = torch.randn(*x.shape[:-1], n_local, d, device=x.device, dtype=x.dtype)
        u_dir = g_dir / g_dir.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        y_loc = r.unsqueeze(-1) * u_dir
    else:
        n_pairs = max(1, n_local // 2)
        u_base = torch.arange(n_pairs, device=x.device, dtype=x.dtype)
        jitter = torch.rand(*x.shape[:-1], n_pairs, device=x.device, dtype=x.dtype)
        u = ((u_base + jitter) / n_pairs).clamp(1e-7, 1.0 - 1e-7)
        alpha_r = alpha if alpha.ndim == u.ndim else alpha.squeeze(-1)
        r = (eps * (1.0 - u).pow(-1.0 / alpha_r)).unsqueeze(-1)
        g_dir = torch.randn(*x.shape[:-1], n_pairs, d, device=x.device, dtype=x.dtype)
        u_dir = g_dir / g_dir.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        step = r * u_dir
        y_loc = torch.cat([step, -step], dim=-2)

    z_loc = x.unsqueeze(-2) + y_loc  # (B, K, M, N1, d)
    log_p_loc = log_p_fn(z_loc)

    if mode != "mis" or omega <= 0.0:
        log_ratio = (log_p_loc - log_px.unsqueeze(-2)).clamp_max(40.0)
        g_est = lambda_eps * torch.exp(log_ratio).mean(dim=-2)
        return is_active * (g_est - lambda_eps)

    log_lambda_eps = torch.log(lambda_eps.clamp_min(1e-30))
    log_nu_loc = log_nd_normalized_outer_jump_density(y_loc, alpha.unsqueeze(-2), eps, d)
    log_prop_loc = log_bulk_proposal_fn(z_loc).detach() if log_bulk_proposal_fn is not None else log_p_loc.detach()
    log_q_loc = _safe_logaddexp(math.log(1.0 - omega) + log_nu_loc, math.log(omega) + log_prop_loc)
    log_w_loc = log_lambda_eps.unsqueeze(-2) + log_p_loc - log_px.unsqueeze(-2) + log_nu_loc - log_q_loc
    contrib_loc = (1.0 - omega) * torch.exp(log_w_loc.clamp_max(40.0)).mean(dim=-2)

    y_bulk = bulk_z.unsqueeze(2) - x.unsqueeze(-2)  # (B, K, M, N2, d)
    active_mask = (y_bulk.norm(dim=-1, keepdim=True) > eps).to(x.dtype)
    log_nu_bulk = log_nd_normalized_outer_jump_density(y_bulk, alpha.unsqueeze(-2), eps, d)
    log_q_bulk = _safe_logaddexp(math.log(1.0 - omega) + log_nu_bulk, math.log(omega) + log_bulk_proposal_z.unsqueeze(2))
    log_w_bulk = (
        log_lambda_eps.unsqueeze(-2)
        + log_p_bulk_z.unsqueeze(2)
        - log_px.unsqueeze(-2)
        + log_nu_bulk
        - log_q_bulk
    )
    contrib_bulk = omega * (active_mask * torch.exp(log_w_bulk.clamp_max(40.0))).mean(dim=-2)

    return is_active * (contrib_loc + contrib_bulk - lambda_eps)


# ==============================================================================
# Architecture B: alpha-Conditioned Gaussian-Student-t Mixture Coupling Flow
# ==============================================================================

class _AffineCouplingBlock(nn.Module):
    """Invertible masked bi-Lipschitz affine coupling layer conditioned on (Phi, t)."""

    def __init__(
        self,
        dim: int,
        mask: torch.Tensor,
        cond_dim: int,
        hidden_dims: list[int],
        activation: str = "silu",
        scale_bound: float = 0.55,
        shift_bound: float = 2.0,
        tail_identity: bool = False,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.register_buffer("mask", mask.to(torch.float32))  # (1, ..., d) with 0/1
        self.scale_bound = float(scale_bound)
        self.shift_bound = float(shift_bound)
        self.tail_identity = bool(tail_identity)
        # Takes full dimension (masked coordinates preserved, active zeroed) + conditioning features
        self.net = _make_mlp(dim + cond_dim, hidden_dims, 2 * dim, activation=activation)

    def _s_and_t(
        self,
        z_kept: torch.Tensor,
        cond: torch.Tensor,
        t_gate: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cond_exp = _expand_like(cond, z_kept.shape)
        t_gate_exp = _expand_like(t_gate, z_kept.shape)
        # Smoothly saturate z_kept past |z| > 4 so tail regions experience pure ray dilation
        # (preserving exact power-law exponent -(d + kappa) without core MLP distortion).
        z_feat = 4.0 * torch.tanh(0.25 * z_kept)
        raw = self.net(torch.cat([z_feat, cond_exp], dim=-1))
        raw_s, raw_shift = raw.chunk(2, dim=-1)
        m_act = 1.0 - self.mask.to(dtype=z_kept.dtype)
        log_s = m_act * t_gate_exp * self.scale_bound * torch.tanh(raw_s)
        shift = m_act * t_gate_exp * self.shift_bound * torch.tanh(raw_shift)
        if self.tail_identity:
            r2_kept = (z_kept * z_kept).sum(dim=-1, keepdim=True)
            gate = 1.0 / (1.0 + (r2_kept / 16.0).pow(3))
            log_s = log_s * gate
            shift = shift * gate
        return log_s, shift

    def forward_push(
        self,
        z: torch.Tensor,
        cond: torch.Tensor,
        t_gate: torch.Tensor,
    ) -> torch.Tensor:
        m = self.mask.to(dtype=z.dtype)
        z_kept = z * m
        log_s, shift = self._s_and_t(z_kept, cond, t_gate)
        return z_kept + (1.0 - m) * (z * torch.exp(log_s) + shift)

    def inverse_pull(
        self,
        y: torch.Tensor,
        cond: torch.Tensor,
        t_gate: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.mask.to(dtype=y.dtype)
        y_kept = y * m
        log_s, shift = self._s_and_t(y_kept, cond, t_gate)
        z = y_kept + (1.0 - m) * ((y - shift) * torch.exp(-log_s))
        log_det_inv = -log_s.sum(dim=-1, keepdim=True)
        return z, log_det_inv


class AlphaConditionedCouplingFlow(nn.Module):
    """Architecture B (d >= 2): Continuous alpha-Conditioned Mixture-Base Coupling Flow.

    Guarantees:
      1. Exact strict positivity: p_hat(x, t) > 0 everywhere in R^d.
      2. Exact whole-space mass conservation: int_{R^d} p_hat(x, t) dx == 1 without truncation.
      3. Closed-form O(1) bidirectional sampling and inverse log_prob (zero root-finding).
      4. Radial power-law tail ||x||^{-(d + kappa)} for alpha < 2, smoothly recovering N(m0, s0^2) at t=0
         and sub-Gaussian tails when alpha -> 2- or lambda_jump == 0.
    """

    def __init__(
        self,
        dim: int = 4,
        num_params: int = 6,
        n_layers: int = 4,
        branch_hidden_dims: list[int] | None = None,
        coupling_hidden_dims: list[int] | None = None,
        latent_dim: int = 48,
        activation: str = "silu",
        drift_degree_gamma: int = 1,
        t_max: float = 1.5,
        use_student_t_base: bool = True,
        fixed_tail_df: float | None = None,
        learnable_tail_df: bool = False,
        param_center: tuple[float, ...] = ND_PARAM_CENTER,
        param_scale: tuple[float, ...] = ND_PARAM_SCALE,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_params = int(num_params)
        self.n_layers = int(n_layers)
        self.latent_dim = int(latent_dim)
        self.drift_degree_gamma = int(drift_degree_gamma)
        self.t_max = float(t_max)
        self.use_student_t_base = bool(use_student_t_base)
        self.fixed_tail_df = None if fixed_tail_df is None else float(fixed_tail_df)
        self.learnable_tail_df = bool(learnable_tail_df)

        branch_hidden_dims = branch_hidden_dims or [64, 64]
        coupling_hidden_dims = coupling_hidden_dims or [64, 64]

        self.register_buffer("param_center", torch.tensor(param_center, dtype=torch.float32))
        self.register_buffer("param_scale", torch.tensor(param_scale, dtype=torch.float32))

        ic_in_dim = 2 * self.dim
        self.ic_encoder = _make_mlp(ic_in_dim, branch_hidden_dims, latent_dim, activation=activation)
        self.param_encoder = _make_mlp(num_params, branch_hidden_dims, latent_dim, activation=activation)
        self.fusion_net = _make_mlp(2 * latent_dim + 1, [latent_dim, latent_dim], latent_dim, activation=activation)

        cond_dim = latent_dim + num_params + 1
        self.mu_head = _make_mlp(cond_dim, [64], self.dim, activation=activation)
        self.log_sig_head = _make_mlp(cond_dim, [64], self.dim, activation=activation)
        self.pi_head = _make_mlp(cond_dim, [48], 1, activation=activation)
        self.nu_head = _make_mlp(cond_dim, [48], 1, activation=activation) if self.learnable_tail_df else None
        if self.nu_head is not None:
            with torch.no_grad():
                nn.init.normal_(self.nu_head[-1].weight, mean=0.0, std=0.02)
                self.nu_head[-1].bias.fill_(-2.0)

        # Circulant DFT eigenvalues on rfft modes k = 0..d//2 with exact Hermitian multiplicities
        k_rfft = torch.arange(self.dim // 2 + 1, dtype=torch.float64)
        self.register_buffer("cos_rfft", torch.cos(2.0 * math.pi * k_rfft / float(self.dim)).to(torch.float32))
        mult = torch.full((self.dim // 2 + 1,), 2.0, dtype=torch.float32)
        mult[0] = 1.0
        if self.dim % 2 == 0:
            mult[-1] = 1.0
        self.register_buffer("rfft_mult", mult)

        is_sp_cal = self.use_student_t_base and (self.fixed_tail_df is None) and (not self.learnable_tail_df)
        blocks: list[_AffineCouplingBlock] = []
        for idx in range(self.n_layers):
            mask = torch.tensor([(j + idx) % 2 == 0 for j in range(self.dim)], dtype=torch.float32)
            blocks.append(
                _AffineCouplingBlock(
                    dim=self.dim,
                    mask=mask,
                    cond_dim=cond_dim,
                    hidden_dims=coupling_hidden_dims,
                    activation=activation,
                    tail_identity=is_sp_cal,
                )
            )
        self.blocks = nn.ModuleList(blocks)
        if self.use_student_t_base and self.fixed_tail_df is None and not self.learnable_tail_df:
            # Glow near-identity residual initialization on time/flow output heads
            with torch.no_grad():
                for head_mod in [self.mu_head, self.log_sig_head, self.pi_head] + [blk.net for blk in self.blocks]:
                    nn.init.normal_(head_mod[-1].weight, mean=0.0, std=0.01)
                    nn.init.zeros_(head_mod[-1].bias)

    def _encode_branch(self, phi: NDOperatorInputs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dtype = phi.params.dtype
        p_norm = (phi.params - self.param_center.to(dtype=dtype)) / self.param_scale.to(dtype=dtype)
        ic_feat = torch.cat([phi.m0, torch.log(phi.s0.clamp_min(1e-3))], dim=-1)
        b_ic = self.ic_encoder(ic_feat)
        b_param = self.param_encoder(p_norm)
        return b_ic, b_param, p_norm

    def _time_conditioning(
        self,
        phi: NDOperatorInputs,
        t_slice: torch.Tensor,
        branch_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Backward-compatible 6-tuple conditioning wrapper."""
        return self._time_conditioning_full(phi, t_slice, branch_state=branch_state)[:6]

    def _time_conditioning_full(
        self,
        phi: NDOperatorInputs,
        t_slice: torch.Tensor,
        branch_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Compute conditioning tensors plus exact circulant mode scales (None for fixed-tail/Gaussian)."""
        if branch_state is None:
            branch_state = self._encode_branch(phi)
        b_ic, b_param, p_norm = branch_state
        B = t_slice.shape[0]
        mid_shape = t_slice.shape[1:-1]
        n_mid = len(mid_shape)
        t_pos = t_slice.clamp_min(0.0)
        t_norm = 2.0 * (t_pos / self.t_max) - 1.0

        b_ic_exp = b_ic.view(B, *([1] * n_mid), self.latent_dim).expand(B, *mid_shape, self.latent_dim)
        b_p_exp = b_param.view(B, *([1] * n_mid), self.latent_dim).expand(B, *mid_shape, self.latent_dim)
        p_norm_exp = p_norm.view(B, *([1] * n_mid), self.num_params).expand(B, *mid_shape, self.num_params)
        b_eff = self.fusion_net(torch.cat([b_ic_exp, b_p_exp, t_norm], dim=-1))
        cond = torch.cat([b_eff, p_norm_exp, t_norm], dim=-1)

        w_t = 1.0 - torch.exp(-2.5 * t_pos)
        m0_exp = phi.m0.view(B, *([1] * n_mid), self.dim).expand(B, *mid_shape, self.dim)
        s0_exp = phi.s0.view(B, *([1] * n_mid), self.dim).expand(B, *mid_shape, self.dim)

        view_scalar = (B,) + (1,) * n_mid + (1,)
        a_v = phi.a.view(*view_scalar).clamp_min(0.05)
        c_v = phi.c_couple.view(*view_scalar).clamp_min(0.0)
        D_v = phi.D.view(*view_scalar).clamp_min(1e-3)
        alpha = phi.alpha.view(*view_scalar)
        lam = phi.lambda_jump.view(*view_scalar).clamp_min(0.0)
        b_nl = phi.b_nl.view(*view_scalar)

        mode_scale_rfft: torch.Tensor | None = None
        c_levy_mean: torch.Tensor | None = None
        is_cal = self.use_student_t_base and (self.fixed_tail_df is None) and (not self.learnable_tail_df)
        if is_cal and self.drift_degree_gamma < 3:
            # Exact circulant Fourier drift e^{t A} m0 and exact mode-specific variance
            cos_r = self.cos_rfft.to(dtype=t_pos.dtype).view(*([1] * (n_mid + 1)), -1)
            mult_r = self.rfft_mult.to(dtype=t_pos.dtype).view(*([1] * (n_mid + 1)), -1)
            eig_r = -(a_v + c_v * (1.0 - cos_r))
            m0_spec = torch.fft.rfft(phi.m0, dim=-1).view(B, *([1] * n_mid), -1)
            mu_phys = torch.fft.irfft(m0_spec * torch.exp(eig_r * t_pos), n=self.dim, dim=-1)

            dec2_r = torch.exp(2.0 * eig_r * t_pos)
            s0_bar_sq = (s0_exp * s0_exp).mean(dim=-1, keepdim=True)
            var_gauss_r = dec2_r * s0_bar_sq + (D_v / (2.0 * (-eig_r).clamp_min(1e-4))) * (1.0 - dec2_r)
            c_levy_r = lam * (1.0 - torch.exp(alpha * eig_r * t_pos)) / (alpha * (-eig_r).clamp_min(1e-4))
            c_levy_mean = (mult_r * c_levy_r).sum(dim=-1, keepdim=True) / float(self.dim)
            levy_core_coef = 2.0 - 0.65 * (2.0 - alpha).clamp_min(0.0)
            var_levy_r = levy_core_coef * (c_levy_r + 1e-12).pow(2.0 / alpha)
            var_r = var_gauss_r + var_levy_r
            var_mean = (mult_r * var_r).sum(dim=-1, keepdim=True) / float(self.dim)
            mode_scale_rfft = torch.sqrt((var_r / var_mean.clamp_min(1e-5)).clamp(0.1, 10.0))

            w0_mean = (mult_r * dec2_r).sum(dim=-1, keepdim=True) / float(self.dim)
            var_diff_mean = (mult_r * ((D_v / (2.0 * (-eig_r).clamp_min(1e-4))) * (1.0 - dec2_r) + var_levy_r)).sum(dim=-1, keepdim=True) / float(self.dim)
            sig_phys = torch.sqrt((w0_mean * (s0_exp * s0_exp) + var_diff_mean).clamp_min(1e-4))
        elif is_cal:
            # Radial-quartic confinement equilibrium scale for d-dimensional coupled Duffing drift
            a_raw = phi.a.view(*view_scalar)
            b_conf = b_nl.clamp_min(0.25)
            D_core = (D_v + 0.5 * lam).clamp_min(0.05)
            a_eff = a_raw - 0.5 * c_v
            d_b = 2.0 * float(self.dim) * b_conf
            var_eq_nl = ((torch.sqrt(a_eff * a_eff + d_b * D_core) + a_eff) / d_b).clamp_min(0.02)
            rate_nl = (d_b * var_eq_nl - a_eff).clamp_min(0.25)
            mu_phys = torch.exp(-rate_nl * t_pos) * m0_exp
            dec2_nl = torch.exp(-2.0 * rate_nl * t_pos)
            sig_phys = torch.sqrt((dec2_nl * (s0_exp * s0_exp) + (1.0 - dec2_nl) * var_eq_nl).clamp_min(1e-4))
            c_levy_mean = lam * (1.0 - torch.exp(-(2.5 * b_conf + 1.2) * t_pos)) / (alpha * b_conf)
        else:
            m0_bar = m0_exp.mean(dim=-1, keepdim=True)
            mu_phys = torch.exp(-a_v * t_pos) * m0_bar + torch.exp(-(a_v + c_v) * t_pos) * (m0_exp - m0_bar)
            rate_eff = torch.sqrt((a_v * (a_v + 2.0 * c_v)).clamp_min(1e-4))
            decay_2 = torch.exp(-2.0 * (a_v + c_v) * t_pos)
            D_eff_v = D_v + (0.45 * lam if self.learnable_tail_df else 0.0)
            var_eq = 0.5 * D_eff_v / rate_eff
            sig_phys = torch.sqrt((decay_2 * (s0_exp * s0_exp) + (1.0 - decay_2) * var_eq).clamp_min(1e-4))

        sig_bound = 0.35 if is_cal else (0.45 if self.use_student_t_base else 0.85)
        mu_bound = 0.25 if is_cal else 0.40
        mu_t = mu_phys + w_t * mu_bound * torch.tanh(self.mu_head(cond))
        sigma_t = sig_phys * torch.exp(w_t * sig_bound * torch.tanh(self.log_sig_head(cond)))

        t_gate = torch.tanh(2.5 * t_pos)

        gamma_eff = float(self.drift_degree_gamma) if self.drift_degree_gamma >= 3 else (
            1.0 + 2.0 * (b_nl > 1e-8).to(t_slice.dtype)
        )
        if self.fixed_tail_df is not None:
            nu = torch.full_like(alpha, self.fixed_tail_df)
        elif self.learnable_tail_df and self.nu_head is not None:
            nu = 1.08 + 25.0 * torch.sigmoid(self.nu_head(cond))
        else:
            nu = (alpha + (gamma_eff - 1.0)).clamp_min(1.05)

        if self.use_student_t_base and (self.fixed_tail_df is not None or self.learnable_tail_df):
            pi_mix = (0.90 if self.learnable_tail_df else 0.85) * t_gate * torch.sigmoid(self.pi_head(cond))
        elif self.use_student_t_base:
            c_da = nd_levy_stable_c(alpha, self.dim)
            if c_levy_mean is None:
                bar_a = (a_v + c_v).clamp_min(0.1)
                c_levy_eff = lam * (1.0 - torch.exp(-alpha * bar_a * t_pos)) / (alpha * bar_a)
            else:
                c_levy_eff = c_levy_mean
            half_d = 0.5 * float(self.dim)
            log_c_stud = (
                torch.lgamma(half_d + 0.5 * nu)
                + 0.5 * nu * torch.log(nu)
                - torch.lgamma(0.5 * nu)
                - half_d * math.log(math.pi)
            )
            sig_t_geom = torch.exp(torch.log(sigma_t.clamp_min(1e-4)).mean(dim=-1, keepdim=True))
            denom = (torch.exp(log_c_stud) * sig_t_geom.pow(nu)).clamp_min(1e-8)
            pi_phys = (c_da * c_levy_eff) / denom
            pi_mod_scale = 0.65 if self.drift_degree_gamma >= 3 else 0.06
            pi_raw = pi_phys * torch.exp(w_t * pi_mod_scale * torch.tanh(self.pi_head(cond)))
            pi_mix = pi_raw * torch.rsqrt(1.0 + (pi_raw.clamp_max(50.0) / 0.95).pow(4)).sqrt()
        else:
            pi_mix = torch.zeros_like(t_pos)

        return cond, t_gate, mu_t, sigma_t, nu, pi_mix, mode_scale_rfft

    def _log_base_density(
        self,
        z: torch.Tensor,
        nu: torch.Tensor,
        pi_mix: torch.Tensor,
    ) -> torch.Tensor:
        z_sq = (z * z).sum(dim=-1, keepdim=True)
        log_gauss = -0.5 * self.dim * math.log(2.0 * math.pi) - 0.5 * z_sq
        if not self.use_student_t_base:
            return log_gauss

        nu_e = _expand_like(nu, z.shape)
        pi_e = _expand_like(pi_mix, z.shape)
        half_d = 0.5 * float(self.dim)
        log_c_st = (
            torch.lgamma(half_d + 0.5 * nu_e)
            - torch.lgamma(0.5 * nu_e)
            - half_d * (math.log(math.pi) + torch.log(nu_e))
        )
        log_studt = log_c_st - (half_d + 0.5 * nu_e) * torch.log1p(z_sq / nu_e)

        has_tail = pi_e > 1e-18
        safe_pi = torch.where(has_tail, pi_e.clamp(1e-30, 1.0 - 1e-7), torch.full_like(pi_e, 1e-30))
        a_term = torch.log1p(-safe_pi) + log_gauss
        b_term = torch.where(has_tail, torch.log(safe_pi) + log_studt, a_term - 80.0)
        return torch.where(has_tail, _safe_logaddexp(a_term, b_term), log_gauss)

    def forward_from_z(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        phi: NDOperatorInputs,
        branch_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Push base latent z through coupling blocks, circulant mode coloring, and global affine map."""
        t_in = t if t.shape[:-1] == z.shape[:-1] else _resolve_nd_t_slice(t)
        cond, t_gate, mu_t, sigma_t, _, _, mode_scale_rfft = self._time_conditioning_full(phi, t_in, branch_state=branch_state)
        cur = z
        for block in self.blocks:
            cur = block.forward_push(cur, cond, t_gate)
        if mode_scale_rfft is not None:
            ms_rfft = _expand_like(mode_scale_rfft, cur.shape[:-1] + (self.dim // 2 + 1,))
            cur = torch.fft.irfft(torch.fft.rfft(cur, dim=-1) * ms_rfft, n=self.dim, dim=-1)
        mu_e = _expand_like(mu_t, cur.shape)
        sig_e = _expand_like(sigma_t, cur.shape)
        return mu_e + sig_e * cur

    def inverse_to_z(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        phi: NDOperatorInputs,
        branch_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pull physical x back to base latent z, returning (z, log_det_inv, nu, pi_mix)."""
        t_in = t if t.shape[:-1] == x.shape[:-1] else _resolve_nd_t_slice(t)
        cond, t_gate, mu_t, sigma_t, nu, pi_mix, mode_scale_rfft = self._time_conditioning_full(phi, t_in, branch_state=branch_state)

        mu_e = _expand_like(mu_t, x.shape)
        sig_e = _expand_like(sigma_t, x.shape)
        y_coord = (x - mu_e) / sig_e
        log_det_total = -torch.log(sig_e).sum(dim=-1, keepdim=True)

        if mode_scale_rfft is not None:
            ms_rfft = _expand_like(mode_scale_rfft, x.shape[:-1] + (self.dim // 2 + 1,))
            y = torch.fft.irfft(torch.fft.rfft(y_coord, dim=-1) / ms_rfft, n=self.dim, dim=-1)
            mult_r = self.rfft_mult.to(dtype=ms_rfft.dtype)
            log_det_total = log_det_total - (mult_r * torch.log(ms_rfft)).sum(dim=-1, keepdim=True)
        else:
            y = y_coord

        z = y
        for block in reversed(self.blocks):
            z, ld_blk = block.inverse_pull(z, cond, t_gate)
            log_det_total = log_det_total + ld_blk
        return z, log_det_total, nu, pi_mix

    def log_prob(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        phi: NDOperatorInputs,
        branch_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Evaluate exact normalized log p_hat(x, t; Phi) on R^d in O(1) closed form."""
        z, log_det_total, nu, pi_mix = self.inverse_to_z(x, t, phi, branch_state=branch_state)
        log_pz = self._log_base_density(z, nu, pi_mix)
        return log_pz + log_det_total

    def prob(self, x: torch.Tensor, t: torch.Tensor, phi: NDOperatorInputs) -> torch.Tensor:
        return torch.exp(self.log_prob(x, t, phi))

    @torch.no_grad()
    def sample(
        self,
        n_samples: int,
        t_slice: torch.Tensor,
        phi: NDOperatorInputs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw exact O(1) independent samples Z_b ~ p_hat(., t; Phi) and compute log p_hat(Z_b, t; Phi)."""
        cond, t_gate, mu_t, sigma_t, nu, pi_mix, mode_scale_rfft = self._time_conditioning_full(phi, t_slice)
        B, K, _ = t_slice.shape
        dtype, device = t_slice.dtype, t_slice.device

        g = torch.randn(B, K, n_samples, self.dim, device=device, dtype=dtype)
        if self.use_student_t_base and bool((pi_mix > 1e-12).any().item()):
            is_st = torch.rand(B, K, n_samples, 1, device=device, dtype=dtype) < pi_mix.unsqueeze(2)
            half_nu = 0.5 * nu.unsqueeze(2).expand(B, K, n_samples, 1)
            chi2 = torch.distributions.Gamma(half_nu, torch.full_like(half_nu, 0.5)).sample()
            scale_st = torch.rsqrt((chi2 / nu.unsqueeze(2)).clamp_min(1e-12))
            z = torch.where(is_st, g * scale_st, g)
        else:
            z = g

        cur = z
        for block in self.blocks:
            cur = block.forward_push(cur, cond, t_gate)
        if mode_scale_rfft is not None:
            ms_rfft = _expand_like(mode_scale_rfft, cur.shape[:-1] + (self.dim // 2 + 1,))
            cur = torch.fft.irfft(torch.fft.rfft(cur, dim=-1) * ms_rfft, n=self.dim, dim=-1)
        mu_e = _expand_like(mu_t, cur.shape)
        sig_e = _expand_like(sigma_t, cur.shape)
        x_samp = mu_e + sig_e * cur

        log_px = self.log_prob(x_samp, t_slice, phi)
        return x_samp, log_px


class NDMixtureOperator(nn.Module):
    """High-dimensional parametric Gaussian / Student-t Mixture Operator (PAPS-GMD-ND / SMM-Operator-ND).

    Preserves strict positivity and whole-space unit mass identically in R^d via M_comp
    diagonal-covariance Gaussian or Student-t components anchored to N(m0, diag(s0^2)) at t=0,
    with exact O(1) sampling and closed-form analytical 1D marginal projections.
    """

    def __init__(
        self,
        dim: int = 4,
        num_params: int = 6,
        n_components: int = 16,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim: int = 48,
        activation: str = "silu",
        t_max: float = 1.5,
        use_student_t: bool = False,
        param_center: tuple[float, ...] = ND_PARAM_CENTER,
        param_scale: tuple[float, ...] = ND_PARAM_SCALE,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_params = int(num_params)
        self.n_components = int(n_components)
        self.latent_dim = int(latent_dim)
        self.t_max = float(t_max)
        self.use_student_t = bool(use_student_t)

        branch_hidden_dims = branch_hidden_dims or [64, 64]
        trunk_hidden_dims = trunk_hidden_dims or [48, 48]
        self.register_buffer("param_center", torch.tensor(param_center, dtype=torch.float32))
        self.register_buffer("param_scale", torch.tensor(param_scale, dtype=torch.float32))

        self.ic_encoder = _make_mlp(2 * self.dim, branch_hidden_dims, latent_dim, activation=activation)
        self.param_encoder = _make_mlp(num_params, branch_hidden_dims, latent_dim, activation=activation)
        self.fusion_net = _make_mlp(2 * latent_dim + 1, [latent_dim], latent_dim, activation=activation)

        cond_dim = latent_dim + num_params + 1
        out_dim = self.n_components * (1 + 2 * self.dim + (1 if self.use_student_t else 0))
        self.mix_head = _make_mlp(cond_dim, trunk_hidden_dims, out_dim, activation=activation)
        with torch.no_grad():
            nn.init.normal_(self.mix_head[-1].weight, mean=0.0, std=0.02)
            self.mix_head[-1].bias.zero_()
            if self.use_student_t:
                self.mix_head[-1].bias[self.n_components * (1 + 2 * self.dim) :].fill_(-2.0)

    def _mixture_params(
        self,
        phi: NDOperatorInputs,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
        dtype = phi.params.dtype
        B = phi.params.shape[0]
        mid_shape = t.shape[1:-1]
        n_mid = len(mid_shape)
        t_pos = t.clamp_min(0.0)
        t_norm = 2.0 * (t_pos / self.t_max) - 1.0

        p_norm = (phi.params - self.param_center.to(dtype=dtype)) / self.param_scale.to(dtype=dtype)
        b_ic = self.ic_encoder(torch.cat([phi.m0, torch.log(phi.s0.clamp_min(1e-3))], dim=-1))
        b_p = self.param_encoder(p_norm)
        b_eff = self.fusion_net(
            torch.cat(
                [
                    b_ic.view(B, *([1] * n_mid), self.latent_dim).expand(B, *mid_shape, self.latent_dim),
                    b_p.view(B, *([1] * n_mid), self.latent_dim).expand(B, *mid_shape, self.latent_dim),
                    t_norm,
                ],
                dim=-1,
            )
        )
        cond = torch.cat([b_eff, p_norm.view(B, *([1] * n_mid), self.num_params).expand(B, *mid_shape, self.num_params), t_norm], dim=-1)
        raw = self.mix_head(cond)

        M = self.n_components
        D = self.dim
        logits = raw[..., :M]
        d_mu = raw[..., M : M + M * D].view(*raw.shape[:-1], M, D)
        d_ls = raw[..., M + M * D : M + 2 * M * D].view(*raw.shape[:-1], M, D)
        log_w = F.log_softmax(logits, dim=-1)

        a_v = phi.a.view(B, *([1] * n_mid), 1, 1).clamp_min(0.05)
        c_v = phi.c_couple.view(B, *([1] * n_mid), 1, 1).clamp_min(0.0)
        D_v = phi.D.view(B, *([1] * n_mid), 1, 1).clamp_min(1e-3)
        lam_v = phi.lambda_jump.view(B, *([1] * n_mid), 1, 1).clamp_min(0.0)
        m0_e = phi.m0.view(B, *([1] * n_mid), 1, D)
        s0_e = phi.s0.view(B, *([1] * n_mid), 1, D).clamp_min(1e-3)
        t_p = t_pos.unsqueeze(-1)
        rate_m = a_v + c_v
        m0_bar = m0_e.mean(dim=-1, keepdim=True)
        m0_phys = torch.exp(-a_v * t_p) * m0_bar + torch.exp(-rate_m * t_p) * (m0_e - m0_bar)
        D_mix = D_v + (0.40 * lam_v if self.use_student_t else 0.0)
        var_diff = torch.exp(-2.0 * rate_m * t_p) * (s0_e ** 2) + (D_mix / (2.0 * rate_m)) * (1.0 - torch.exp(-2.0 * rate_m * t_p))
        sig_phys = torch.sqrt(var_diff.clamp_min(1e-4))

        w_t = torch.tanh(2.5 * t_p)
        means = m0_phys + w_t * 1.2 * torch.tanh(d_mu)
        sigmas = sig_phys * torch.exp(w_t * 0.65 * torch.tanh(d_ls))
        nus = (1.15 + 24.0 * torch.sigmoid(raw[..., M + 2 * M * D :])) if self.use_student_t else None
        gate_ic = 1.0 - torch.exp(-6.0 * t_pos)
        return log_w, means, sigmas, nus, gate_ic, phi.m0.view(B, *([1] * n_mid), D), phi.s0.view(B, *([1] * n_mid), D).clamp_min(1e-3)

    def log_prob(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        phi: NDOperatorInputs,
    ) -> torch.Tensor:
        t_in = t if t.shape[:-1] == x.shape[:-1] else _expand_like(_resolve_nd_t_slice(t), x.shape)
        log_w, means, sigmas, nus, gate_ic, m0_ic, s0_ic = self._mixture_params(phi, t_in)
        df = (x.unsqueeze(-2) - means) / sigmas
        if nus is None:
            comp_log = log_w + (-0.5 * math.log(2.0 * math.pi) - torch.log(sigmas) - 0.5 * (df * df)).sum(dim=-1)
        else:
            half_d = 0.5 * float(self.dim)
            log_c = (
                torch.lgamma(half_d + 0.5 * nus)
                - torch.lgamma(0.5 * nus)
                - half_d * (math.log(math.pi) + torch.log(nus))
                - torch.log(sigmas).sum(dim=-1)
            )
            comp_log = log_w + log_c - (half_d + 0.5 * nus) * torch.log1p((df * df).sum(dim=-1) / nus)
        m_val = comp_log.amax(dim=-1, keepdim=True).detach()
        log_mix = m_val + torch.log(torch.exp((comp_log - m_val).clamp_min(-80.0)).sum(dim=-1, keepdim=True).clamp_min(1e-38))
        if not self.use_student_t:
            return log_mix
        df_ic = (x - m0_ic) / s0_ic
        log_ic = (-0.5 * math.log(2.0 * math.pi) - torch.log(s0_ic) - 0.5 * (df_ic * df_ic)).sum(dim=-1, keepdim=True)
        has_mix = gate_ic > 1e-18
        safe_g = torch.where(has_mix, gate_ic.clamp(1e-30, 1.0 - 1e-7), torch.full_like(gate_ic, 1e-30))
        a_t = torch.log1p(-safe_g) + log_ic
        b_t = torch.where(has_mix, torch.log(safe_g) + log_mix, a_t - 80.0)
        return torch.where(has_mix, _safe_logaddexp(a_t, b_t), log_ic)

    def prob(self, x: torch.Tensor, t: torch.Tensor, phi: NDOperatorInputs) -> torch.Tensor:
        return torch.exp(self.log_prob(x, t, phi))

    @torch.no_grad()
    def sample(
        self,
        n_samples: int,
        t_slice: torch.Tensor,
        phi: NDOperatorInputs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        log_w, means, sigmas, nus, gate_ic, m0_ic, s0_ic = self._mixture_params(phi, t_slice)
        B, K, M, D = means.shape
        device, dtype = means.device, means.dtype
        probs = torch.exp(log_w).clamp_min(1e-30)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        idx = torch.multinomial(probs.reshape(B * K, M), n_samples, replacement=True).view(B, K, n_samples)
        idx_e = idx.unsqueeze(-1).expand(B, K, n_samples, D)
        m_draw = torch.gather(means, dim=2, index=idx_e)
        s_draw = torch.gather(sigmas, dim=2, index=idx_e)
        g = torch.randn_like(m_draw)
        if nus is not None:
            nu_draw = torch.gather(nus, dim=2, index=idx).unsqueeze(-1)
            chi2 = torch.distributions.Gamma(0.5 * nu_draw, torch.full_like(nu_draw, 0.5)).sample()
            t_draw = g * torch.rsqrt((chi2 / nu_draw).clamp_min(1e-12))
            x_mix = m_draw + s_draw * t_draw
            is_mix = torch.rand(B, K, n_samples, 1, device=device, dtype=dtype) < gate_ic.unsqueeze(2)
            x_ic = m0_ic.unsqueeze(2) + s0_ic.unsqueeze(2) * torch.randn_like(m_draw)
            x_samp = torch.where(is_mix, x_mix, x_ic)
        else:
            x_samp = m_draw + s_draw * g
        return x_samp, self.log_prob(x_samp, t_slice, phi)

    @torch.no_grad()
    def marginal_1d_pdf(
        self,
        s_grid: torch.Tensor | "np.ndarray",
        u_vec: torch.Tensor | "np.ndarray",
        t_val: float,
        phi: NDOperatorInputs,
    ) -> "np.ndarray":
        """Exact closed-form 1D projected PDF along unit vector u_vec (zero MC noise)."""
        import numpy as np
        device = phi.params.device
        dtype = phi.params.dtype
        s_t = torch.as_tensor(s_grid, dtype=dtype, device=device).view(1, 1, -1, 1)
        u_t = torch.as_tensor(u_vec, dtype=dtype, device=device).view(1, 1, 1, self.dim)
        t_t = torch.tensor([[[t_val]]], dtype=dtype, device=device)
        log_w, means, sigmas, nus, gate_ic, m0_ic, s0_ic = self._mixture_params(phi, t_t)
        # Reshape (1, 1, M, D) -> (1, 1, 1, M, D) to broadcast against s_t (1, 1, S, 1)
        mu_u = (means.unsqueeze(2) * u_t.unsqueeze(3)).sum(dim=-1)  # (1, 1, 1, M)
        sig_u = torch.sqrt(((sigmas.unsqueeze(2) * u_t.unsqueeze(3)) ** 2).sum(dim=-1).clamp_min(1e-12))
        lw_u = log_w.unsqueeze(2)
        df_u = (s_t - mu_u) / sig_u
        if nus is None:
            clog = lw_u - 0.5 * math.log(2.0 * math.pi) - torch.log(sig_u) - 0.5 * (df_u * df_u)
            pdf = torch.exp(torch.logsumexp(clog, dim=-1)).squeeze().cpu().numpy().astype(np.float64)
            return pdf
        nu_u = nus.unsqueeze(2)
        log_c1 = (
            torch.lgamma(0.5 * (nu_u + 1.0))
            - torch.lgamma(0.5 * nu_u)
            - 0.5 * (math.log(math.pi) + torch.log(nu_u))
            - torch.log(sig_u)
        )
        clog = lw_u + log_c1 - 0.5 * (nu_u + 1.0) * torch.log1p((df_u * df_u) / nu_u)
        pdf_mix = torch.exp(torch.logsumexp(clog, dim=-1)).squeeze(-1)
        mu0_u = (m0_ic * u_t.squeeze(2)).sum(dim=-1, keepdim=True)
        sig0_u = torch.sqrt(((s0_ic * u_t.squeeze(2)) ** 2).sum(dim=-1, keepdim=True).clamp_min(1e-12))
        s_sq = ((s_t.squeeze(-1) - mu0_u) / sig0_u) ** 2
        pdf_ic = torch.exp(-0.5 * math.log(2.0 * math.pi) - torch.log(sig0_u) - 0.5 * s_sq)
        g_val = float(gate_ic.item())
        out = (1.0 - g_val) * pdf_ic + g_val * pdf_mix
        return out.squeeze().cpu().numpy().astype(np.float64)


class NDScorePINNOperator(nn.Module):
    """High-dimensional parametric Score-PINN Operator (operator extension of Score-fPINN, Hu et al. 2024).

    Models the residual score field around the analytical transient Gaussian reference via
    6-node Gauss-Legendre path integration and smooth antithetic defensive IS normalization log Z(t; Phi).
    """

    def __init__(
        self,
        dim: int = 4,
        num_params: int = 6,
        branch_hidden_dims: list[int] | None = None,
        score_hidden_dims: list[int] | None = None,
        latent_dim: int = 48,
        activation: str = "silu",
        t_max: float = 1.5,
        n_norm: int = 192,
        param_center: tuple[float, ...] = ND_PARAM_CENTER,
        param_scale: tuple[float, ...] = ND_PARAM_SCALE,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_params = int(num_params)
        self.latent_dim = int(latent_dim)
        self.t_max = float(t_max)
        self.n_norm = int(n_norm)
        branch_hidden_dims = branch_hidden_dims or [64, 64]
        score_hidden_dims = score_hidden_dims or [64, 64]

        self.register_buffer("param_center", torch.tensor(param_center, dtype=torch.float32))
        self.register_buffer("param_scale", torch.tensor(param_scale, dtype=torch.float32))

        self.ic_encoder = _make_mlp(2 * self.dim, branch_hidden_dims, latent_dim, activation=activation)
        self.param_encoder = _make_mlp(num_params, branch_hidden_dims, latent_dim, activation=activation)
        self.fusion_net = _make_mlp(2 * latent_dim + 1, [latent_dim, latent_dim], latent_dim, activation=activation)
        cond_dim = latent_dim + num_params + 1
        self.score_net = _make_mlp(self.dim + cond_dim, score_hidden_dims, self.dim, activation=activation)
        with torch.no_grad():
            nn.init.normal_(self.score_net[-1].weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.score_net[-1].bias)

        # 6-node GL quadrature on [0, 1] for differentiable path integration
        p_n, p_w, _, _ = gauss_legendre_1d(6)
        self.register_buffer("path_s", 0.5 * (p_n + 1.0), persistent=False)
        self.register_buffer("path_w", 0.5 * p_w, persistent=False)

        # Deterministic antithetic Gaussian + Student-t2 importance ensemble in standardized z-space
        gen = torch.Generator().manual_seed(137 + self.dim)
        n_half = max(2, (self.n_norm // 2 // 2) * 2)
        n_q = n_half // 2
        z_g_half = torch.randn((n_q, self.dim), generator=gen, dtype=torch.float64)
        z_g = torch.cat([z_g_half, -z_g_half], dim=0)
        g_for_t = torch.randn((n_q, self.dim), generator=gen, dtype=torch.float64)
        e1 = -torch.log(torch.rand((n_q, 1), generator=gen, dtype=torch.float64).clamp_min(1e-12))
        z_t_half = g_for_t * torch.rsqrt(e1.clamp_min(1e-12))
        z_t = torch.cat([z_t_half, -z_t_half], dim=0)
        z_all = torch.cat([z_g, z_t], dim=0)  # (2 * n_half, d)

        z_sq = (z_all * z_all).sum(dim=-1, keepdim=True)
        half_d = 0.5 * float(self.dim)
        log_g = -half_d * math.log(2.0 * math.pi) - 0.5 * z_sq
        log_c_t2 = math.lgamma(half_d + 1.0) - half_d * math.log(2.0 * math.pi)
        log_t2 = log_c_t2 - (half_d + 1.0) * torch.log1p(0.5 * z_sq)
        log_qz = torch.logaddexp(math.log(0.5) + log_g, math.log(0.5) + log_t2)
        log_num_gauss = log_g - log_qz  # log(N(z; 0, I_d) / q_z(z))

        self.register_buffer("norm_z", z_all.to(torch.float32), persistent=False)
        self.register_buffer("norm_log_weight", (log_num_gauss - math.log(float(z_all.shape[0]))).to(torch.float32), persistent=False)

    def _ref_conditioning(
        self,
        phi: NDOperatorInputs,
        t_slice: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dtype = phi.params.dtype
        B = phi.params.shape[0]
        mid_shape = t_slice.shape[1:-1]
        n_mid = len(mid_shape)
        t_pos = t_slice.clamp_min(0.0)
        t_norm = 2.0 * (t_pos / self.t_max) - 1.0

        p_norm = (phi.params - self.param_center.to(dtype=dtype)) / self.param_scale.to(dtype=dtype)
        b_ic = self.ic_encoder(torch.cat([phi.m0, torch.log(phi.s0.clamp_min(1e-3))], dim=-1))
        b_param = self.param_encoder(p_norm)
        b_ic_e = b_ic.view(B, *([1] * n_mid), self.latent_dim).expand(B, *mid_shape, self.latent_dim)
        b_p_e = b_param.view(B, *([1] * n_mid), self.latent_dim).expand(B, *mid_shape, self.latent_dim)
        p_norm_e = p_norm.view(B, *([1] * n_mid), self.num_params).expand(B, *mid_shape, self.num_params)
        b_eff = self.fusion_net(torch.cat([b_ic_e, b_p_e, t_norm], dim=-1))
        cond = torch.cat([b_eff, p_norm_e, t_norm], dim=-1)

        view_s = (B,) + (1,) * n_mid + (1,)
        a_v = phi.a.view(*view_s).clamp_min(0.05)
        c_v = phi.c_couple.view(*view_s).clamp_min(0.0)
        D_v = (phi.D + 0.5 * phi.lambda_jump).view(*view_s).clamp_min(1e-3)
        m0_e = phi.m0.view(B, *([1] * n_mid), self.dim).expand(B, *mid_shape, self.dim)
        s0_e = phi.s0.view(B, *([1] * n_mid), self.dim).expand(B, *mid_shape, self.dim)
        m0_bar = m0_e.mean(dim=-1, keepdim=True)
        mu_phys = torch.exp(-a_v * t_pos) * m0_bar + torch.exp(-(a_v + c_v) * t_pos) * (m0_e - m0_bar)
        rate_eff = torch.sqrt((a_v * (a_v + 2.0 * c_v)).clamp_min(1e-4))
        dec2 = torch.exp(-2.0 * (a_v + c_v) * t_pos)
        var_eq = 0.5 * D_v / rate_eff
        sig_phys = torch.sqrt((dec2 * (s0_e * s0_e) + (1.0 - dec2) * var_eq).clamp_min(1e-4))
        return cond, mu_phys, sig_phys

    def _path_integral(
        self,
        diff: torch.Tensor,
        cond: torch.Tensor,
        t_in: torch.Tensor,
    ) -> torch.Tensor:
        dtype = diff.dtype
        P = self.path_s.shape[0]
        tau_s = self.path_s.to(dtype=dtype).view(*([1] * (diff.ndim - 1)), P, 1)
        tau_w = self.path_w.to(dtype=dtype).view(*([1] * (diff.ndim - 1)), P, 1)
        d_path = tau_s * diff.unsqueeze(-2)  # (..., P, d)
        r_sq = (d_path * d_path).sum(dim=-1, keepdim=True)
        cond_e = cond.unsqueeze(-2).expand(*diff.shape[:-1], P, cond.shape[-1])
        r_vec = (4.0 * torch.tanh(self.score_net(torch.cat([d_path / 3.0, cond_e], dim=-1)) / 4.0)) / (1.0 + 0.10 * r_sq)
        path_int = ((diff.unsqueeze(-2) * r_vec).sum(dim=-1, keepdim=True) * tau_w).sum(dim=-2)
        gate_t = torch.tanh(3.0 * t_in.clamp_min(0.0))
        return gate_t * path_int

    def _compute_log_z(
        self,
        phi: NDOperatorInputs,
        t_z: torch.Tensor,
    ) -> torch.Tensor:
        cond_k, mu_k, sig_k = self._ref_conditioning(phi, t_z)
        dtype = t_z.dtype
        B, K, _ = t_z.shape
        Q = self.norm_z.shape[0]
        z_q = self.norm_z.to(dtype=dtype).view(1, 1, Q, self.dim).expand(B, K, Q, self.dim)
        diff_q = sig_k.unsqueeze(2) * z_q
        cond_q = cond_k.unsqueeze(2).expand(B, K, Q, cond_k.shape[-1])
        t_q = t_z.unsqueeze(2).expand(B, K, Q, 1)
        path_q = self._path_integral(diff_q, cond_q, t_q)
        lw64 = (path_q + self.norm_log_weight.to(dtype=dtype).view(1, 1, Q, 1)).to(torch.float64)
        m64 = lw64.amax(dim=2, keepdim=True).detach()
        lz64 = m64.squeeze(2) + torch.log(torch.exp((lw64 - m64).clamp_min(-120.0)).sum(dim=2).clamp_min(1e-300))
        return lz64.to(dtype=dtype)

    def log_prob(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        phi: NDOperatorInputs,
    ) -> torch.Tensor:
        t_in = t if t.shape[:-1] == x.shape[:-1] else _expand_like(_resolve_nd_t_slice(t), x.shape)
        cond, mu_phys, sig_phys = self._ref_conditioning(phi, t_in)
        diff = x - mu_phys
        df = diff / sig_phys
        log_ref = (-0.5 * math.log(2.0 * math.pi) - torch.log(sig_phys) - 0.5 * (df * df)).sum(dim=-1, keepdim=True)
        path_x = self._path_integral(diff, cond, t_in)
        raw_lp = (log_ref + path_x).clamp(-450.0, 120.0)

        t_z = t_in if (t_in.ndim == 3 and t.shape[:-1] != x.shape[:-1]) else _resolve_nd_t_slice(t_in.mean(dim=tuple(range(2, t_in.ndim - 1))) if t_in.ndim > 3 else t_in)
        log_z = self._compute_log_z(phi, t_z)
        return raw_lp - _expand_like(log_z, raw_lp.shape)

    def prob(self, x: torch.Tensor, t: torch.Tensor, phi: NDOperatorInputs) -> torch.Tensor:
        return torch.exp(self.log_prob(x, t, phi))

    @torch.no_grad()
    def sample(
        self,
        n_samples: int,
        t_slice: torch.Tensor,
        phi: NDOperatorInputs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, mu_k, sig_k = self._ref_conditioning(phi, t_slice)
        B, K, _ = t_slice.shape
        device, dtype = mu_k.device, mu_k.dtype
        z_s = torch.randn(B, K, n_samples, self.dim, device=device, dtype=dtype)
        x_s = mu_k.unsqueeze(2) + sig_k.unsqueeze(2) * z_s
        lp_s = (-0.5 * math.log(2.0 * math.pi) - torch.log(sig_k.unsqueeze(2)) - 0.5 * (z_s * z_s)).sum(dim=-1, keepdim=True)
        return x_s, lp_s


class NDLevyScoreOperator(nn.Module):
    """High-dimensional parametric Levy-Score operator with adaptive heavy-tail path integration."""

    def __init__(
        self,
        dim: int = 4,
        num_params: int = 6,
        branch_hidden_dims: list[int] | None = None,
        score_hidden_dims: list[int] | None = None,
        latent_dim: int = 48,
        activation: str = "silu",
        t_max: float = 1.5,
        n_norm: int = 256,
        param_center: tuple[float, ...] = ND_PARAM_CENTER,
        param_scale: tuple[float, ...] = ND_PARAM_SCALE,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_params = int(num_params)
        self.latent_dim = int(latent_dim)
        self.t_max = float(t_max)
        self.n_norm = int(n_norm)
        branch_hidden_dims = branch_hidden_dims or [64, 64]
        score_hidden_dims = score_hidden_dims or [64, 64]

        self.register_buffer("param_center", torch.tensor(param_center, dtype=torch.float32))
        self.register_buffer("param_scale", torch.tensor(param_scale, dtype=torch.float32))

        self.ic_encoder = _make_mlp(2 * self.dim, branch_hidden_dims, latent_dim, activation=activation)
        self.param_encoder = _make_mlp(num_params, branch_hidden_dims, latent_dim, activation=activation)
        self.fusion_net = _make_mlp(2 * latent_dim + 1, [latent_dim, latent_dim], latent_dim, activation=activation)
        cond_dim = latent_dim + num_params + 1
        self.score_net = _make_mlp(self.dim + cond_dim, score_hidden_dims, self.dim, activation=activation)
        self.nu_head = _make_mlp(cond_dim, [48], 1, activation=activation)
        self.pi_head = _make_mlp(cond_dim, [48], 1, activation=activation)
        with torch.no_grad():
            nn.init.normal_(self.score_net[-1].weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.score_net[-1].bias)
            nn.init.normal_(self.nu_head[-1].weight, mean=0.0, std=0.02)
            self.nu_head[-1].bias.fill_(-1.8)
            nn.init.normal_(self.pi_head[-1].weight, mean=0.0, std=0.02)
            self.pi_head[-1].bias.fill_(-0.5)

        p_n, p_w, _, _ = gauss_legendre_1d(6)
        self.register_buffer("path_s", 0.5 * (p_n + 1.0), persistent=False)
        self.register_buffer("path_w", 0.5 * p_w, persistent=False)

        # Antithetic 0.5*N(0, I_d) + 0.5*t_1(0, I_d) Cauchy importance ensemble in standardized z-space
        gen = torch.Generator().manual_seed(211 + self.dim)
        n_half = max(2, (self.n_norm // 2 // 2) * 2)
        n_q = n_half // 2
        z_g_half = torch.randn((n_q, self.dim), generator=gen, dtype=torch.float64)
        z_g = torch.cat([z_g_half, -z_g_half], dim=0)
        g_c = torch.randn((n_q, self.dim), generator=gen, dtype=torch.float64)
        chi1 = torch.randn((n_q, 1), generator=gen, dtype=torch.float64).abs().clamp_min(1e-4)
        z_c_half = g_c / chi1
        z_c = torch.cat([z_c_half, -z_c_half], dim=0)
        z_all = torch.cat([z_g, z_c], dim=0)

        z_sq = (z_all * z_all).sum(dim=-1, keepdim=True)
        half_d = 0.5 * float(self.dim)
        log_g = -half_d * math.log(2.0 * math.pi) - 0.5 * z_sq
        log_c_cauchy = math.lgamma(half_d + 0.5) - 0.5 * math.log(math.pi) - half_d * math.log(math.pi)
        log_cauchy = log_c_cauchy - (half_d + 0.5) * torch.log1p(z_sq)
        log_qz = torch.logaddexp(math.log(0.5) + log_g, math.log(0.5) + log_cauchy)

        self.register_buffer("norm_z", z_all.to(torch.float32), persistent=False)
        self.register_buffer("norm_log_qz", (log_qz + math.log(float(z_all.shape[0]))).to(torch.float32), persistent=False)

    def _ref_conditioning(
        self,
        phi: NDOperatorInputs,
        t_slice: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dtype = phi.params.dtype
        B = phi.params.shape[0]
        mid_shape = t_slice.shape[1:-1]
        n_mid = len(mid_shape)
        t_pos = t_slice.clamp_min(0.0)
        t_norm = 2.0 * (t_pos / self.t_max) - 1.0

        p_norm = (phi.params - self.param_center.to(dtype=dtype)) / self.param_scale.to(dtype=dtype)
        b_ic = self.ic_encoder(torch.cat([phi.m0, torch.log(phi.s0.clamp_min(1e-3))], dim=-1))
        b_param = self.param_encoder(p_norm)
        b_ic_e = b_ic.view(B, *([1] * n_mid), self.latent_dim).expand(B, *mid_shape, self.latent_dim)
        b_p_e = b_param.view(B, *([1] * n_mid), self.latent_dim).expand(B, *mid_shape, self.latent_dim)
        p_norm_e = p_norm.view(B, *([1] * n_mid), self.num_params).expand(B, *mid_shape, self.num_params)
        b_eff = self.fusion_net(torch.cat([b_ic_e, b_p_e, t_norm], dim=-1))
        cond = torch.cat([b_eff, p_norm_e, t_norm], dim=-1)

        view_s = (B,) + (1,) * n_mid + (1,)
        a_v = phi.a.view(*view_s).clamp_min(0.05)
        c_v = phi.c_couple.view(*view_s).clamp_min(0.0)
        D_v = (phi.D + 0.45 * phi.lambda_jump).view(*view_s).clamp_min(1e-3)
        m0_e = phi.m0.view(B, *([1] * n_mid), self.dim).expand(B, *mid_shape, self.dim)
        s0_e = phi.s0.view(B, *([1] * n_mid), self.dim).expand(B, *mid_shape, self.dim)
        m0_bar = m0_e.mean(dim=-1, keepdim=True)
        mu_phys = torch.exp(-a_v * t_pos) * m0_bar + torch.exp(-(a_v + c_v) * t_pos) * (m0_e - m0_bar)
        rate_eff = torch.sqrt((a_v * (a_v + 2.0 * c_v)).clamp_min(1e-4))
        dec2 = torch.exp(-2.0 * (a_v + c_v) * t_pos)
        var_eq = 0.5 * D_v / rate_eff
        sig_phys = torch.sqrt((dec2 * (s0_e * s0_e) + (1.0 - dec2) * var_eq).clamp_min(1e-4))

        nu_t = 1.25 + 22.0 * torch.sigmoid(self.nu_head(cond))
        pi_t = 0.85 * (1.0 - torch.exp(-2.0 * t_pos)) * torch.sigmoid(self.pi_head(cond))
        return cond, mu_phys, sig_phys, nu_t, pi_t

    def _log_ref_standardized(
        self,
        z_std: torch.Tensor,
        nu_t: torch.Tensor,
        pi_t: torch.Tensor,
    ) -> torch.Tensor:
        z_sq = (z_std * z_std).sum(dim=-1, keepdim=True)
        half_d = 0.5 * float(self.dim)
        log_gauss_z = -half_d * math.log(2.0 * math.pi) - 0.5 * z_sq
        nu_e = _expand_like(nu_t, z_std.shape)
        pi_e = _expand_like(pi_t, z_std.shape)
        log_c_st = (
            torch.lgamma(half_d + 0.5 * nu_e)
            - torch.lgamma(0.5 * nu_e)
            - half_d * (math.log(math.pi) + torch.log(nu_e))
        )
        log_studt_z = log_c_st - (half_d + 0.5 * nu_e) * torch.log1p(z_sq / nu_e)
        has_tail = pi_e > 1e-16
        safe_pi = torch.where(has_tail, pi_e.clamp(1e-24, 1.0 - 1e-6), torch.full_like(pi_e, 1e-24))
        a_term = torch.log1p(-safe_pi) + log_gauss_z
        b_term = torch.where(has_tail, torch.log(safe_pi) + log_studt_z, a_term - 80.0)
        return torch.where(has_tail, _safe_logaddexp(a_term, b_term), log_gauss_z)

    def _path_integral(
        self,
        diff: torch.Tensor,
        cond: torch.Tensor,
        t_in: torch.Tensor,
    ) -> torch.Tensor:
        dtype = diff.dtype
        P = self.path_s.shape[0]
        tau_s = self.path_s.to(dtype=dtype).view(*([1] * (diff.ndim - 1)), P, 1)
        tau_w = self.path_w.to(dtype=dtype).view(*([1] * (diff.ndim - 1)), P, 1)
        d_path = tau_s * diff.unsqueeze(-2)
        r_sq = (d_path * d_path).sum(dim=-1, keepdim=True)
        cond_e = cond.unsqueeze(-2).expand(*diff.shape[:-1], P, cond.shape[-1])
        r_vec = (4.0 * torch.tanh(self.score_net(torch.cat([d_path / 3.0, cond_e], dim=-1)) / 4.0)) / (1.0 + 0.08 * r_sq)
        path_int = ((diff.unsqueeze(-2) * r_vec).sum(dim=-1, keepdim=True) * tau_w).sum(dim=-2)
        gate_t = torch.tanh(3.0 * t_in.clamp_min(0.0))
        return gate_t * path_int

    def _compute_log_z(
        self,
        phi: NDOperatorInputs,
        t_z: torch.Tensor,
    ) -> torch.Tensor:
        cond_k, _, sig_k, nu_k, pi_k = self._ref_conditioning(phi, t_z)
        dtype = t_z.dtype
        B, K, _ = t_z.shape
        Q = self.norm_z.shape[0]
        z_q = self.norm_z.to(dtype=dtype).view(1, 1, Q, self.dim).expand(B, K, Q, self.dim)
        diff_q = sig_k.unsqueeze(2) * z_q
        cond_q = cond_k.unsqueeze(2).expand(B, K, Q, cond_k.shape[-1])
        t_q = t_z.unsqueeze(2).expand(B, K, Q, 1)
        path_q = self._path_integral(diff_q, cond_q, t_q)
        log_ref_z = self._log_ref_standardized(z_q, nu_k.unsqueeze(2), pi_k.unsqueeze(2))
        log_w0 = (log_ref_z - self.norm_log_qz.to(dtype=dtype).view(1, 1, Q, 1)).to(torch.float64)
        m0 = log_w0.amax(dim=2, keepdim=True).detach()
        lz0 = m0.squeeze(2) + torch.log(torch.exp((log_w0 - m0).clamp_min(-120.0)).sum(dim=2).clamp_min(1e-300))
        lw64 = log_w0 + path_q.to(torch.float64)
        m64 = lw64.amax(dim=2, keepdim=True).detach()
        lz64 = m64.squeeze(2) + torch.log(torch.exp((lw64 - m64).clamp_min(-120.0)).sum(dim=2).clamp_min(1e-300))
        return (lz64 - lz0).to(dtype=dtype)

    def log_prob(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        phi: NDOperatorInputs,
    ) -> torch.Tensor:
        t_in = t if t.shape[:-1] == x.shape[:-1] else _expand_like(_resolve_nd_t_slice(t), x.shape)
        cond, mu_phys, sig_phys, nu_t, pi_t = self._ref_conditioning(phi, t_in)
        diff = x - mu_phys
        df = diff / sig_phys
        log_ref = self._log_ref_standardized(df, nu_t, pi_t) - torch.log(sig_phys).sum(dim=-1, keepdim=True)
        path_x = self._path_integral(diff, cond, t_in)
        raw_lp = (log_ref + path_x).clamp(-450.0, 120.0)

        t_z = t_in if (t_in.ndim == 3 and t.shape[:-1] != x.shape[:-1]) else _resolve_nd_t_slice(t_in.mean(dim=tuple(range(2, t_in.ndim - 1))) if t_in.ndim > 3 else t_in)
        log_z = self._compute_log_z(phi, t_z)
        return raw_lp - _expand_like(log_z, raw_lp.shape)

    def prob(self, x: torch.Tensor, t: torch.Tensor, phi: NDOperatorInputs) -> torch.Tensor:
        return torch.exp(self.log_prob(x, t, phi))

    @torch.no_grad()
    def sample(
        self,
        n_samples: int,
        t_slice: torch.Tensor,
        phi: NDOperatorInputs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, mu_k, sig_k, nu_k, pi_k = self._ref_conditioning(phi, t_slice)
        B, K, _ = t_slice.shape
        device, dtype = mu_k.device, mu_k.dtype
        z_g = torch.randn(B, K, n_samples, self.dim, device=device, dtype=dtype)
        g_t = torch.randn(B, K, n_samples, self.dim, device=device, dtype=dtype)
        half_nu = 0.5 * nu_k.unsqueeze(2).expand(B, K, n_samples, 1).clamp_min(0.5)
        rate_t = torch.full_like(half_nu, 0.5)
        chi2 = torch.distributions.Gamma(half_nu, rate_t).sample()
        z_st = g_t * torch.rsqrt((chi2 / (2.0 * half_nu)).clamp_min(1e-6))
        is_tail = torch.rand(B, K, n_samples, 1, device=device, dtype=dtype) < pi_k.unsqueeze(2)
        z_s = torch.where(is_tail, z_st, z_g)
        x_s = mu_k.unsqueeze(2) + sig_k.unsqueeze(2) * z_s
        lp_s = self.log_prob(x_s, t_slice, phi)
        return x_s, lp_s



class SoftPenaltyNDDeepONet(nn.Module):
    """High-dimensional vanilla DeepONet without positivity or mass normalization constraints."""

    def __init__(
        self,
        dim: int = 4,
        num_params: int = 6,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim: int = 48,
        activation: str = "silu",
        coord_scale: float = 4.0,
        t_max: float = 1.5,
        param_center: tuple[float, ...] = ND_PARAM_CENTER,
        param_scale: tuple[float, ...] = ND_PARAM_SCALE,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.coord_scale = float(coord_scale)
        self.t_max = float(t_max)
        branch_hidden_dims = branch_hidden_dims or [64, 64]
        trunk_hidden_dims = trunk_hidden_dims or [64, 64]

        self.register_buffer("param_center", torch.tensor(param_center, dtype=torch.float32))
        self.register_buffer("param_scale", torch.tensor(param_scale, dtype=torch.float32))
        self.ic_enc = _make_mlp(2 * self.dim, branch_hidden_dims, latent_dim, activation=activation)
        self.p_enc = _make_mlp(num_params, branch_hidden_dims, latent_dim, activation=activation)
        self.fusion = _make_mlp(2 * latent_dim + 1, [latent_dim], latent_dim, activation=activation)
        self.trunk = _make_mlp(self.dim + 1, trunk_hidden_dims, latent_dim, activation=activation)
        self.bias = nn.Parameter(torch.zeros(1))

    def _branch_at_t(self, phi: NDOperatorInputs, t: torch.Tensor) -> torch.Tensor:
        dtype = phi.params.dtype
        B = phi.params.shape[0]
        mid_shape = t.shape[1:-1]
        n_mid = len(mid_shape)
        p_norm = (phi.params - self.param_center.to(dtype=dtype)) / self.param_scale.to(dtype=dtype)
        b_ic = self.ic_enc(torch.cat([phi.m0, torch.log(phi.s0.clamp_min(1e-3))], dim=-1))
        b_p = self.p_enc(p_norm)
        t_norm = 2.0 * (t.clamp_min(0.0) / self.t_max) - 1.0
        b_ic_e = b_ic.view(B, *([1] * n_mid), -1).expand(B, *mid_shape, b_ic.shape[-1])
        b_p_e = b_p.view(B, *([1] * n_mid), -1).expand(B, *mid_shape, b_p.shape[-1])
        return self.fusion(torch.cat([b_ic_e, b_p_e, t_norm], dim=-1))

    def forward_density(self, x: torch.Tensor, t: torch.Tensor, phi: NDOperatorInputs) -> torch.Tensor:
        t_exp = t if t.shape[:-1] == x.shape[:-1] else _expand_like(_resolve_nd_t_slice(t), x.shape)
        b_t = self._branch_at_t(phi, t_exp)
        inp = torch.cat([x / self.coord_scale, 2.0 * (t_exp / self.t_max) - 1.0], dim=-1)
        tau = self.trunk(inp)
        return (b_t * tau).sum(dim=-1, keepdim=True) + self.bias

    def prob(self, x: torch.Tensor, t: torch.Tensor, phi: NDOperatorInputs) -> torch.Tensor:
        return self.forward_density(x, t, phi)


# ==============================================================================
# d-Dimensional Ring-Coupled Drift & Log-PIDE / Direct Losses
# ==============================================================================

def ring_coupled_drift_and_div(
    x: torch.Tensor,
    phi: NDOperatorInputs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ring-coupled nonlinear Levy oscillator drift & exact closed-form divergence in R^d.

    f_i(x) = -a x_i + c_couple * (0.5*(x_{i-1} + x_{i+1}) - x_i) - b_nl * x_i^3.
    div f(x) = -d * (a + c_couple) - 3 * b_nl * sum_i x_i^2.
    """
    d = x.shape[-1]
    view_b = (phi.params.shape[0],) + (1,) * (x.ndim - 1)
    a = phi.a.view(*view_b)
    c_cp = phi.c_couple.view(*view_b)
    b_nl = phi.b_nl.view(*view_b)

    x_left = torch.roll(x, shifts=1, dims=-1)
    x_right = torch.roll(x, shifts=-1, dims=-1)
    f_val = -a * x + c_cp * (0.5 * (x_left + x_right) - x) - b_nl * (x * x * x)
    div_f = -float(d) * (a + c_cp) - 3.0 * b_nl * (x * x).sum(dim=-1, keepdim=True)
    return f_val, div_f


def compute_nd_log_pide_loss(
    model: AlphaConditionedCouplingFlow,
    x: torch.Tensor,
    t_slice: torch.Tensor,
    phi: NDOperatorInputs,
    eps: float = 0.05,
    n_local: int = 12,
    n_bulk: int = 24,
    omega: float = 0.5,
    laplacian_mode: str = "hutchinson",
    n_hutchinson: int = 2,
    nl_mode: str = "mis",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Exact or Hutchinson-trace Log-PIDE residual loss on R^d."""
    d = x.shape[-1]
    x_req = x if x.requires_grad else x.detach().requires_grad_(True)
    t_req = _resolve_nd_t_slice(t_slice)
    t_exp = t_req.detach().unsqueeze(2).expand(*x_req.shape[:-1], 1).clone().requires_grad_(True)

    ell = model.log_prob(x_req, t_exp, phi)
    dt_ell, grad_x = torch.autograd.grad(ell.sum(), [t_exp, x_req], create_graph=True)

    if laplacian_mode == "exact":
        lap_ell = torch.zeros_like(ell)
        for i in range(d):
            g_i = torch.autograd.grad(grad_x[..., i].sum(), x_req, create_graph=True, retain_graph=True)[0]
            lap_ell = lap_ell + g_i[..., i : i + 1]
    else:
        lap_acc = torch.zeros_like(ell)
        for _ in range(n_hutchinson):
            v = (2.0 * torch.randint(0, 2, x_req.shape, device=x_req.device, dtype=x_req.dtype) - 1.0).detach()
            gv = (grad_x * v).sum()
            hvp = torch.autograd.grad(gv, x_req, create_graph=True, retain_graph=True)[0]
            lap_acc = lap_acc + (hvp * v).sum(dim=-1, keepdim=True)
        lap_ell = lap_acc / float(n_hutchinson)

    f_val, div_f = ring_coupled_drift_and_div(x_req, phi)
    B = phi.params.shape[0]
    D_val = phi.D.view(B, 1, 1, 1)
    alpha = phi.alpha.view(B, 1, 1, 1)
    lam = phi.lambda_jump.view(B, 1, 1, 1)
    D_eff = compute_nd_effective_diffusion(D_val, alpha, lam, eps=eps, d=d)

    grad_sq = (grad_x * grad_x).sum(dim=-1, keepdim=True)
    local_res = dt_ell + div_f + (f_val * grad_x).sum(dim=-1, keepdim=True) - 0.5 * D_eff * (lap_ell + grad_sq)

    has_jumps = bool(((lam > 0.0) & (alpha < 2.0)).any().item())
    if has_jumps:
        t_det = t_req.detach()
        x_det = x_req.detach()
        log_px_nl = model.log_prob(x_det, t_det, phi)
        bulk_z, log_bulk_prop_z = model.sample(n_bulk, t_det, phi)
        log_p_bulk_z = model.log_prob(bulk_z, t_det, phi)

        def log_p_loc_fn(z_loc: torch.Tensor) -> torch.Tensor:
            return model.log_prob(z_loc, t_det, phi)

        nl_term = estimate_nd_nonlocal_mis(
            log_p_fn=log_p_loc_fn,
            x=x_det,
            log_px=log_px_nl,
            alpha=alpha,
            lambda_jump=lam,
            eps=eps,
            d=d,
            bulk_z=bulk_z,
            log_bulk_proposal_z=log_bulk_prop_z.detach(),
            log_p_bulk_z=log_p_bulk_z,
            n_local=n_local,
            omega=omega,
            antithetic=(nl_mode != "naive"),
            mode=nl_mode,
        )
        res = local_res - nl_term
    else:
        res = local_res

    loss = F.huber_loss(res, torch.zeros_like(res), delta=5.0)
    return loss, res


def compute_nd_soft_penalty_loss(
    model: SoftPenaltyNDDeepONet,
    x_pde: torch.Tensor,
    t_pde: torch.Tensor,
    phi: NDOperatorInputs,
    x_ic: torch.Tensor,
    p_ic_true: torch.Tensor,
    mc_box_half_width: float = 4.0,
    n_mc_box: int = 128,
    eps: float = 0.05,
    n_local: int = 12,
    lambda_ic: float = 20.0,
    lambda_mass: float = 15.0,
    lambda_pos: float = 15.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Direct density PIDE + truncated-box MC mass/positivity penalty baseline for R^d."""
    d = x_pde.shape[-1]
    x_req = x_pde.detach().requires_grad_(True)
    t_exp = t_pde.detach().unsqueeze(2).expand(*x_req.shape[:-1], 1).clone().requires_grad_(True)

    p = model.prob(x_req, t_exp, phi)
    dp_dt, grad_p = torch.autograd.grad(p.sum(), [t_exp, x_req], create_graph=True)
    lap_acc = torch.zeros_like(p)
    for _ in range(2):
        v = (2.0 * torch.randint(0, 2, x_req.shape, device=x_req.device, dtype=x_req.dtype) - 1.0).detach()
        hvp = torch.autograd.grad((grad_p * v).sum(), x_req, create_graph=True, retain_graph=True)[0]
        lap_acc = lap_acc + (hvp * v).sum(dim=-1, keepdim=True)
    lap_p = 0.5 * lap_acc

    f_val, div_f = ring_coupled_drift_and_div(x_req, phi)
    B = phi.params.shape[0]
    D_val = phi.D.view(B, 1, 1, 1)
    alpha = phi.alpha.view(B, 1, 1, 1)
    lam = phi.lambda_jump.view(B, 1, 1, 1)
    D_eff = compute_nd_effective_diffusion(D_val, alpha, lam, eps=eps, d=d)

    local_pde = dp_dt + p * div_f + (f_val * grad_p).sum(dim=-1, keepdim=True) - 0.5 * D_eff * lap_p

    # Nonlocal residual using detached shifts on d-D outer Pareto jumps
    has_jumps = bool(((lam > 0.0) & (alpha < 2.0)).any().item())
    if has_jumps:
        x_det = x_req.detach()
        t_det = t_pde.detach()
        p_det = model.prob(x_det, t_det, phi)
        n_pairs = max(1, n_local // 2)
        u_base = torch.arange(n_pairs, device=x_det.device, dtype=x_det.dtype)
        u = ((u_base + torch.rand(*x_det.shape[:-1], n_pairs, device=x_det.device, dtype=x_det.dtype)) / n_pairs).clamp(1e-7, 1.0 - 1e-7)
        r = (eps * (1.0 - u).pow(-1.0 / alpha)).unsqueeze(-1)
        g_dir = torch.randn(*x_det.shape[:-1], n_pairs, d, device=x_det.device, dtype=x_det.dtype)
        u_dir = g_dir / g_dir.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        y_loc = torch.cat([r * u_dir, -r * u_dir], dim=-2)
        pz = model.prob(x_det.unsqueeze(-2) + y_loc, t_det, phi)
        lam_eps = compute_nd_outer_jump_rate(alpha, lam, eps, d)
        nl_p = (lam_eps > 0.0).to(x_det.dtype) * lam_eps * (pz.mean(dim=-2) - p_det)
        res = local_pde - nl_p
    else:
        res = local_pde

    loss_pde = (res * res).mean()

    # IC loss
    t_zero = torch.zeros(B, 1, 1, device=x_ic.device, dtype=x_ic.dtype)
    p_ic_pred = model.prob(x_ic.unsqueeze(1), t_zero, phi).squeeze(1)
    loss_ic = ((p_ic_pred - p_ic_true) ** 2).mean()

    # Soft normalization & positivity on truncated [-L, L]^d box via Monte Carlo
    L = mc_box_half_width
    vol = (2.0 * L) ** d
    K = t_pde.shape[1]
    x_box = (2.0 * torch.rand(B, K, n_mc_box, d, device=x_pde.device, dtype=x_pde.dtype) - 1.0) * L
    p_box = model.prob(x_box, t_pde, phi)
    mass_box = vol * p_box.mean(dim=2)
    loss_mass = ((mass_box - 1.0) ** 2).mean()
    loss_pos = (F.relu(-p_box) ** 2).mean() + (F.relu(-p_ic_pred) ** 2).mean()

    total = loss_pde + lambda_ic * loss_ic + lambda_mass * loss_mass + lambda_pos * loss_pos
    return total, {"pde": float(loss_pde.item()), "ic": float(loss_ic.item()), "mass": float(loss_mass.item())}


# ==============================================================================
# Analytical Fourier Marginals/Projections & Kanter Isotropic SDE Monte Carlo
# ==============================================================================

def build_ring_drift_matrix(d: int, a: float, c_couple: float) -> np.ndarray:
    """Build linear d x d drift matrix A for dx = A x dt."""
    A = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        A[i, i] = -(a + c_couple)
        A[i, (i - 1) % d] += 0.5 * c_couple
        A[i, (i + 1) % d] += 0.5 * c_couple
    return A


def analytical_nd_coupled_ou_1d_projection_pdf(
    s_grid: np.ndarray,
    t: float,
    u_proj: np.ndarray,
    m0: np.ndarray,
    s0: np.ndarray,
    a: float,
    c_couple: float,
    D: float,
    alpha: float,
    lambda_jump: float,
    k_max: float = 40.0,
    n_k: int = 2400,
    n_t_quad: int = 24,
) -> np.ndarray:
    """Exact 1D Fourier marginal/projection density for u^T X(t) of the d-D coupled alpha-stable OU SDE.

    For unit vector u_proj (d,), the characteristic function of S = u^T X(t) is:
        phi_S(k) = exp(i k u^T e^{tA} m0 - 0.5 k^2 (u^T e^{tA} diag(s0^2) e^{tA^T} u + 2D int_0^t ||e^{sA^T} u||^2 ds)
                       - lambda_jump |k|^alpha int_0^t ||e^{sA^T} u||^alpha ds).
    """
    d = len(m0)
    u = np.asarray(u_proj, dtype=np.float64)
    A = build_ring_drift_matrix(d, a, c_couple)
    exp_tA = expm(t * A)
    mu_eff = float(u @ exp_tA @ m0)
    e_tAT_u = exp_tA.T @ u
    var0 = float(np.sum((e_tAT_u * s0) ** 2))

    if t <= 0.0:
        sig = math.sqrt(max(var0, 1e-12))
        return np.exp(-0.5 * ((s_grid - mu_eff) / sig) ** 2) / (math.sqrt(2.0 * math.pi) * sig)

    gl_x, gl_w = np.polynomial.legendre.leggauss(n_t_quad)
    tau_pts = 0.5 * t * (gl_x + 1.0)
    tau_wts = 0.5 * t * gl_w

    int_d2 = 0.0
    int_alpha = 0.0
    AT = A.T
    for tau, wt in zip(tau_pts, tau_wts):
        v = expm(tau * AT) @ u
        vn = float(np.linalg.norm(v))
        int_d2 += wt * (vn ** 2)
        int_alpha += wt * (vn ** alpha)

    var_gauss = max(var0 + D * int_d2, 0.0)
    gamma_a = max(lambda_jump * int_alpha, 0.0)

    k_pts, k_wts = np.polynomial.legendre.leggauss(64)
    # Composite GL over [0, k_max] for sub-percent tails
    n_seg = 20
    edges = np.linspace(0.0, k_max, n_seg + 1)
    k_all = []
    w_all = []
    for i in range(n_seg):
        mid = 0.5 * (edges[i] + edges[i + 1])
        half = 0.5 * (edges[i + 1] - edges[i])
        k_all.append(mid + half * k_pts)
        w_all.append(half * k_wts)
    k_vec = np.concatenate(k_all)
    w_vec = np.concatenate(w_all)

    damp = np.exp(-0.5 * var_gauss * (k_vec ** 2) - gamma_a * (k_vec ** alpha))
    phase = np.cos((s_grid[:, None] - mu_eff) * k_vec[None, :])
    pdf = (1.0 / math.pi) * np.sum(phase * (damp * w_vec)[None, :], axis=1)
    return np.maximum(pdf, 0.0)


def simulate_nd_coupled_levy_sde_mc(
    d: int,
    t: float,
    m0: np.ndarray,
    s0: np.ndarray,
    a: float,
    c_couple: float,
    b_nl: float,
    D: float,
    alpha: float,
    lambda_jump: float,
    n_paths: int = 200_000,
    dt: float = 0.02,
    seed: int = 42,
) -> np.ndarray:
    """Exact Euler-Maruyama SDE MC on R^d using Kanter's isotropic (alpha/2)-stable subordinator."""
    rng = np.random.default_rng(seed)
    n_steps = max(1, int(round(t / dt)))
    h = t / n_steps
    X = m0[None, :] + s0[None, :] * rng.normal(size=(n_paths, d))
    sig_w = math.sqrt(D * h)
    # Isotropic symmetric alpha-stable jump with char func exp(-h * lam * ||k||^alpha)
    # obtained via dL = (2 * h * lam * S_{alpha/2})^{1/2} * G / sqrt(2) -> check scaling!
    # Check: E[exp(i k^T sqrt(S) G)] = E[exp(-0.5 ||k||^2 S)] = exp(-c_sub (0.5 ||k||^2)^{alpha/2})!
    # Want exp(-h * lam * ||k||^alpha) => need c_sub = 2^{alpha/2} * h * lam,
    # i.e. dL = sqrt(2) * (h * lam)^{1/alpha} * sqrt(S_{alpha/2}) * G where E[e^{-s S}] = exp(-s^{alpha/2}).
    sub_alpha = 0.5 * alpha
    jump_scale = math.sqrt(2.0) * ((lambda_jump * h) ** (1.0 / alpha)) if (lambda_jump > 0.0 and alpha < 2.0) else 0.0
    if alpha >= 2.0 and lambda_jump > 0.0:
        sig_w = math.sqrt((D + 2.0 * lambda_jump) * h)

    for _ in range(n_steps):
        x_l = np.roll(X, 1, axis=1)
        x_r = np.roll(X, -1, axis=1)
        if b_nl != 0.0:
            xc = np.clip(X, -1e6, 1e6)
            drift = -a * X + c_couple * (0.5 * (x_l + x_r) - X) - b_nl * (xc * xc * xc)
            # Tamed Euler step prevents finite-time blowup under cubic drift + large Levy jumps
            drift_step = (h * drift) / (1.0 + h * np.abs(drift))
            X = X + drift_step + sig_w * rng.normal(size=(n_paths, d))
        else:
            drift = -a * X + c_couple * (0.5 * (x_l + x_r) - X)
            X = X + h * drift + sig_w * rng.normal(size=(n_paths, d))
        if jump_scale > 0.0:
            # Kanter (1975) exact positive (alpha/2)-stable subordinator with Laplace exp(-s^{alpha/2})
            U = rng.uniform(1e-7, math.pi - 1e-7, size=n_paths)
            E = rng.exponential(scale=1.0, size=n_paths).clip(min=1e-12)
            a_sub = sub_alpha
            num = np.sin(a_sub * U) * ((np.sin((1.0 - a_sub) * U)) ** ((1.0 - a_sub) / a_sub))
            den = ((np.sin(U)) ** (1.0 / a_sub)) * (E ** ((1.0 - a_sub) / a_sub))
            S = np.maximum(num / np.maximum(den, 1e-30), 0.0)
            G = rng.normal(size=(n_paths, d))
            X = X + jump_scale * np.sqrt(S)[:, None] * G

    return X
