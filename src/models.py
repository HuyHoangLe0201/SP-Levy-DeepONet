"""DeepONet architectures: Compactified Tail-Matched Gibbs-DeepONet & baselines."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.compactification import (
    _cap_confining_energy,
    _stable_logaddexp_gated,
    forward_u,
    inverse_x,
    log_abs_det_jacobian_u_wrt_x,
    log_pullback_envelope_and_jacobian,
    log_tail_envelope,
)
from src.levy_quadrature import levy_stable_c1
from src.utils import composite_gauss_legendre_1d, gauss_legendre_1d


@dataclass
class OperatorInputs:
    """Container for DeepONet operator conditioning inputs Phi = (p0_sensors, params).

    params columns (shape B, 5): [a, b, D, alpha, lambda_jump]
      - drift f(x) = a * x - b * x^3 (with b = 0 for Ornstein-Uhlenbeck)
      - diffusion D > 0
      - Levy stability index alpha in (0, 2]
      - jump intensity lambda_jump >= 0
    """

    p0_sensors: torch.Tensor
    params: torch.Tensor

    @property
    def a(self) -> torch.Tensor:
        return self.params[:, 0]

    @property
    def b(self) -> torch.Tensor:
        return self.params[:, 1]

    @property
    def D(self) -> torch.Tensor:
        return self.params[:, 2]

    @property
    def alpha(self) -> torch.Tensor:
        return self.params[:, 3]

    @property
    def lambda_jump(self) -> torch.Tensor:
        return self.params[:, 4]


def _make_mlp(
    in_dim: int,
    hidden_dims: list[int],
    out_dim: int,
    activation: str = "silu",
) -> nn.Sequential:
    act_cls = nn.SiLU if activation.lower() == "silu" else nn.Tanh
    layers: list[nn.Module] = []
    cur = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(cur, h))
        layers.append(act_cls())
        cur = h
    layers.append(nn.Linear(cur, out_dim))
    return nn.Sequential(*layers)


class FourierFeatureEmbedding(nn.Module):
    """Fixed random Fourier feature mapping concatenated with raw coordinates."""

    def __init__(self, in_dim: int, num_features: int, scale: float = 1.0) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_features = num_features
        if num_features > 0:
            B = torch.randn(in_dim, num_features) * scale
            self.register_buffer("B", B)
        else:
            self.register_buffer("B", torch.empty(in_dim, 0))

    @property
    def out_dim(self) -> int:
        return self.in_dim + 2 * self.num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_features == 0:
            return x
        proj = 2.0 * math.pi * torch.matmul(x, self.B)
        return torch.cat([x, torch.sin(proj), torch.cos(proj)], dim=-1)


@dataclass
class BranchEncoding:
    """Two-stream branch representation separating p0 encoding from PDE parameters."""

    b_p0: torch.Tensor
    b_param: torch.Tensor
    p_norm: torch.Tensor
    asym_gate: torch.Tensor
    m0_hat: torch.Tensor
    s0_hat: torch.Tensor


class BranchNet(nn.Module):
    """Causal two-stream MIONet branch encoder for p0(x) and PDE parameters."""

    def __init__(
        self,
        num_sensors: int,
        num_params: int,
        hidden_dims: list[int],
        latent_dim: int,
        activation: str = "silu",
        param_center: tuple[float, ...] = (0.0, 1.0, 0.3, 1.65, 0.25),
        param_scale: tuple[float, ...] = (1.0, 1.0, 0.25, 0.35, 0.25),
        sensor_half_width: float = 5.0,
    ) -> None:
        super().__init__()
        self.register_buffer("param_center", torch.tensor(param_center, dtype=torch.float32))
        self.register_buffer("param_scale", torch.tensor(param_scale, dtype=torch.float32))
        self.register_buffer("sensor_grid", torch.linspace(-sensor_half_width, sensor_half_width, num_sensors), persistent=False)
        self.p0_net = _make_mlp(2 * num_sensors, hidden_dims, latent_dim, activation=activation)
        self.param_net = _make_mlp(num_params, hidden_dims, latent_dim, activation=activation)

    def normalize_params(self, phi: OperatorInputs) -> torch.Tensor:
        dtype = phi.p0_sensors.dtype
        return (phi.params - self.param_center.to(dtype=dtype)) / self.param_scale.to(dtype=dtype)

    def forward(self, phi: OperatorInputs) -> BranchEncoding:
        p0_s = phi.p0_sensors
        log_p0 = 0.2 * torch.log(p0_s.clamp_min(1e-4))
        p_norm = self.normalize_params(phi)
        b_p0 = self.p0_net(torch.cat([p0_s, log_p0], dim=-1))
        b_param = self.param_net(p_norm)
        p0_odd_sq = ((p0_s - p0_s.flip(-1)) ** 2).mean(dim=-1, keepdim=True)
        asym_gate = p0_odd_sq / (1e-4 + p0_odd_sq)

        sg = self.sensor_grid.to(dtype=p0_s.dtype)
        w = torch.ones_like(sg)
        w[0] = 0.5
        w[-1] = 0.5
        p_pos = p0_s.clamp_min(0.0)
        mass = (p_pos * w).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        m0_hat = ((p_pos * w * sg).sum(dim=-1, keepdim=True) / mass).clamp(-3.5, 3.5)
        var_hat = ((p_pos * w * (sg - m0_hat) ** 2).sum(dim=-1, keepdim=True) / mass).clamp(0.04, 9.0)
        s0_hat = torch.sqrt(var_hat)
        return BranchEncoding(b_p0=b_p0, b_param=b_param, p_norm=p_norm, asym_gate=asym_gate, m0_hat=m0_hat, s0_hat=s0_hat)

    @staticmethod
    def combine_at_time(enc: BranchEncoding, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Causal gating: at t=0 depends strictly on p0; for t>0 smoothly engages PDE params."""
        n_mid = t.ndim - 2
        B = enc.b_p0.shape[0]
        b_p0_exp = enc.b_p0.view(B, *([1] * n_mid), enc.b_p0.shape[-1])
        b_param_exp = enc.b_param.view(B, *([1] * n_mid), enc.b_param.shape[-1])
        t_pos = t.clamp_min(0.0)
        g = t_pos / (1.0 + t_pos)
        b_eff = b_p0_exp + g * (b_param_exp + b_p0_exp * b_param_exp)
        p_norm_g = g * enc.p_norm.view(B, *([1] * n_mid), enc.p_norm.shape[-1])
        return b_eff, p_norm_g


class TrunkNet(nn.Module):
    """Encodes compactified coordinate u(x) and normalized time t into trunk features tau(u, t)."""

    def __init__(
        self,
        coord_dim: int,
        hidden_dims: list[int],
        latent_dim: int,
        fourier_features: int = 32,
        t_max: float = 2.0,
        activation: str = "silu",
        fourier_scale: float = 0.35,
    ) -> None:
        super().__init__()
        self.t_max = t_max
        self.embed = FourierFeatureEmbedding(coord_dim + 1, fourier_features, scale=fourier_scale)
        self.net = _make_mlp(self.embed.out_dim, hidden_dims, latent_dim, activation=activation)

    def forward(self, u: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_norm = 2.0 * (t / self.t_max) - 1.0
        inp = torch.cat([u, t_norm], dim=-1)
        return self.net(self.embed(inp))


class CompactifiedGibbsDeepONet(nn.Module):
    """Architecture A: Whole-space Compactified Tail-Matched Gibbs-DeepONet (1D).

    Guarantees strict positivity p_hat > 0 and whole-space mass conservation
    int_R p_hat(x, t) dx = 1 without artificial domain truncation.
    """

    def __init__(
        self,
        num_sensors: int = 64,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim: int = 64,
        fourier_features: int = 32,
        activation: str = "silu",
        ell: float = 2.0,
        drift_degree_gamma: int = 3,
        t_max: float = 2.0,
        n_quadrature: int = 128,
        tail_exponent_correction: bool = False,
        tail_scale_learnable: bool = False,
    ) -> None:
        super().__init__()
        branch_hidden_dims = branch_hidden_dims or [128, 128, 128]
        trunk_hidden_dims = trunk_hidden_dims or [128, 128, 128]
        self.ell = float(ell)
        self.drift_degree_gamma = int(drift_degree_gamma)
        self.t_max = float(t_max)
        self.latent_dim = int(latent_dim)
        self.tail_exponent_correction = bool(tail_exponent_correction)
        self.tail_scale_learnable = bool(tail_scale_learnable)

        f_scale = 0.50 if self.drift_degree_gamma >= 3 else 0.35
        init_out_scale = 0.65
        self.branch = BranchNet(num_sensors, 5, branch_hidden_dims, latent_dim, activation=activation)
        self.trunk = TrunkNet(
            1,
            trunk_hidden_dims,
            latent_dim,
            fourier_features=fourier_features,
            t_max=t_max,
            activation=activation,
            fourier_scale=f_scale,
        )
        self.out_scale = nn.Parameter(torch.tensor(init_out_scale))
        self.time_fusion = _make_mlp(2 * latent_dim + 5 + 1, [latent_dim], latent_dim, activation=activation)
        with torch.no_grad():
            nn.init.zeros_(self.time_fusion[-1].weight)
            nn.init.zeros_(self.time_fusion[-1].bias)

        # Modulates (delta_kappa, beta_pde, gamma_tail, mu_pde[, c2_pde][, d_scale]) for t > 0; ic_beta_head handles t = 0 causally
        self.ic_beta_head = _make_mlp(latent_dim, [32], 2, activation=activation)
        tail_out_dim = (5 if self.drift_degree_gamma >= 3 else 4) + (1 if self.tail_scale_learnable else 0)
        self.tail_head = _make_mlp(latent_dim + 6, [64, 32], tail_out_dim, activation=activation)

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
        p_norm_exp = enc.p_norm.view(B, *([1] * n_mid), enc.p_norm.shape[-1]).expand(*target_prefix, 5)
        t_pos = t.clamp_min(0.0)
        t_norm = 2.0 * (t_pos / self.t_max) - 1.0
        g = 1.0 - torch.exp(-3.5 * t_pos)
        delta_b = self.time_fusion(torch.cat([b_p0_exp, b_param_exp, p_norm_exp, t_norm], dim=-1))
        b_eff = b_p0_exp + g * (b_param_exp + b_p0_exp * b_param_exp + delta_b)
        p_norm_g = g * p_norm_exp
        return b_eff, p_norm_g

    def encode_branch(self, phi: OperatorInputs) -> BranchEncoding:
        return self.branch(phi)

    @torch.no_grad()
    def _compute_s_no_gl(self, b_vec: BranchEncoding, t: torch.Tensor) -> torch.Tensor:
        """Evaluate s_NO(u_q, t; Phi) across quadrature nodes cleanly without M-dim duplication."""
        u_gl = self.gl_nodes.to(dtype=t.dtype)
        Q = u_gl.shape[0]
        if t.ndim == 3:
            B, K, _ = t.shape
            u_q = u_gl.view(1, 1, Q, 1).expand(B, K, Q, 1)
            t_q = t.detach().unsqueeze(2).expand(B, K, Q, 1)
            return self._s_no(u_q, t_q, b_vec).squeeze(-1)
        if t.ndim == 4:
            B, K, M, _ = t.shape
            t_det = t.detach()
            if M == 1 or bool(((t_det - t_det[:, :, :1, :]).abs().max() == 0).item()):
                t_k = t_det[:, :, 0, :]
                u_q = u_gl.view(1, 1, Q, 1).expand(B, K, Q, 1)
                t_q = t_k.unsqueeze(2).expand(B, K, Q, 1)
                return self._s_no(u_q, t_q, b_vec).squeeze(-1).unsqueeze(2).expand(B, K, M, Q)
            u_q = u_gl.view(1, 1, 1, Q, 1).expand(B, K, M, Q, 1)
            t_q = t_det.unsqueeze(3).expand(B, K, M, Q, 1)
            return self._s_no(u_q, t_q, b_vec).squeeze(-1)
        if t.ndim == 5:
            B, K, M, N, _ = t.shape
            t_det = t.detach()
            if (M == 1 and N == 1) or bool(((t_det - t_det[:, :, :1, :1, :]).abs().max() == 0).item()):
                t_k = t_det[:, :, 0, 0, :]
                u_q = u_gl.view(1, 1, Q, 1).expand(B, K, Q, 1)
                t_q = t_k.unsqueeze(2).expand(B, K, Q, 1)
                return self._s_no(u_q, t_q, b_vec).squeeze(-1).unsqueeze(2).unsqueeze(3).expand(B, K, M, N, Q)
            u_q = u_gl.view(1, 1, 1, 1, Q, 1).expand(B, K, M, N, Q, 1)
            t_q = t_det.unsqueeze(4).expand(B, K, M, N, Q, 1)
            return self._s_no(u_q, t_q, b_vec).squeeze(-1)
        raise ValueError(f"Unsupported t rank {t.ndim}")

    def _envelope_params(
        self,
        b_vec: BranchEncoding,
        t: torch.Tensor,
        phi: OperatorInputs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Backward-compatible 6-tuple wrapper around `_envelope_params_with_scale`."""
        return self._envelope_params_with_scale(b_vec, t, phi)[:6]

    def _envelope_params_with_scale(
        self,
        b_vec: BranchEncoding,
        t: torch.Tensor,
        phi: OperatorInputs,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
    ]:
        """Compute (kappa, beta_conf, pi_tail, mu, c2_quad, c1_lin, tail_scale) broadcastable to t's shape (..., 1)."""
        t_norm = 2.0 * (t / self.t_max) - 1.0
        b_eff, p_norm_g = self._combine_fast(b_vec, t)
        target_prefix = t.shape[:-1]
        b_eff_exp = b_eff.expand(*target_prefix, self.latent_dim)
        p_norm_exp = p_norm_g.expand(*target_prefix, 5)
        raw = self.tail_head(torch.cat([b_eff_exp, p_norm_exp, t_norm], dim=-1))

        B = b_vec.b_p0.shape[0]
        alpha = phi.alpha.view(B, *([1] * (t.ndim - 1)))
        lam = phi.lambda_jump.view(B, *([1] * (t.ndim - 1)))
        D_val = phi.D.view(B, *([1] * (t.ndim - 1))).clamp_min(0.05)

        kappa_base = alpha + float(self.drift_degree_gamma - 1)
        if self.tail_exponent_correction:
            dk_scale = 0.035 if self.drift_degree_gamma >= 3 else 0.25
            delta_kappa = dk_scale * torch.tanh(raw[..., 0:1])
            kappa = (kappa_base + delta_kappa).clamp_min(1.05)
        else:
            kappa = kappa_base.clamp_min(1.05)

        ic_out = self.ic_beta_head(b_vec.b_p0)
        ic_raw = ic_out[:, 0:1].view(B, *([1] * (t.ndim - 1)))
        ic_mu_raw = ic_out[:, 1:2].view(B, *([1] * (t.ndim - 1)))
        t_pos = t.clamp_min(0.0)
        m0_hat = b_vec.m0_hat.view(B, *([1] * (t.ndim - 1)))
        s0_hat = b_vec.s0_hat.view(B, *([1] * (t.ndim - 1)))

        u_gl = self.gl_nodes.to(dtype=t.dtype)
        w_gl = self.gl_weights.to(dtype=t.dtype)
        s_gl = u_gl * u_gl
        oms_gl = (1.0 - s_gl).clamp_min(1e-12)
        r_sig_gl = (u_gl / oms_gl).clamp(-1e3, 1e3)
        r2_gl = (s_gl / (oms_gl * oms_gl)).clamp_max(1e6)
        ljac_gl = math.log(self.ell) + torch.log1p(s_gl) - 2.0 * torch.log(oms_gl) + torch.log(w_gl)

        if self.drift_degree_gamma == 1:
            a_conf = (-phi.a).view(B, *([1] * (t.ndim - 1))).clamp(0.25, 2.5)
            exp_at = torch.exp(-a_conf * t_pos)
            exp_2at = torch.exp(-2.0 * a_conf * t_pos)
            w_ou = 1.0 - exp_2at
            alpha_gate_ou = torch.tanh((2.0 - alpha).clamp_min(0.0) / 0.01).pow(6)
            levy_gate_ou = alpha_gate_ou * (lam.clamp_min(0.0) / (0.05 + lam.clamp_min(0.0)))

            mu = exp_at * m0_hat + w_ou * 0.12 * levy_gate_ou * torch.tanh(raw[..., 3:4])
            D_diff_ou = D_val + 2.0 * (1.0 - alpha_gate_ou) * lam.clamp_min(0.0)
            var_diff = (exp_2at * (s0_hat * s0_hat) + (D_diff_ou / (2.0 * a_conf)) * w_ou).clamp_min(1e-4)
            beta_conf = ((0.5 * (self.ell ** 2) / var_diff) * torch.exp(0.35 * levy_gate_ou * torch.tanh(raw[..., 1:2]))).clamp(0.10, 25.0)

            c_levy = lam.clamp_min(0.0) * (1.0 - torch.exp(-alpha * a_conf * t_pos)) / (alpha * a_conf)
            tail_scale_phys = torch.sqrt(2.0 * var_diff + (c_levy + 1e-12).pow(2.0 / alpha)).clamp(0.35, 2.50)
            tail_scale = tail_scale_phys * torch.exp(0.35 * torch.tanh(raw[..., -1:])) if self.tail_scale_learnable else tail_scale_phys

            bp_gl = beta_conf * r2_gl
            ll_gl = -_cap_confining_energy(bp_gl) + ljac_gl
            m_gl = ll_gl.amax(dim=-1, keepdim=True).detach()
            z_core = torch.exp(m_gl) * torch.exp((ll_gl - m_gl).clamp_min(-80.0)).sum(dim=-1, keepdim=True).clamp_min(1e-30)

            c1_alpha = levy_stable_c1(alpha).clamp_min(0.0)
            gamma_tail = torch.exp(1.2 * torch.tanh(raw[..., 2:3]))
            ell_tail_scale = torch.exp(-(1.0 + kappa) * torch.log(tail_scale))
            pi_tail = z_core * ell_tail_scale * c_levy * c1_alpha * alpha_gate_ou * gamma_tail
            return kappa, beta_conf, pi_tail, mu, None, None, tail_scale

        mu_duff = torch.zeros_like(t)
        mu_ic = (0.85 * m0_hat + 0.50 * torch.tanh(ic_mu_raw)).clamp(-2.5, 2.5)
        beta_ic = ((0.5 * (self.ell ** 2) / (s0_hat * s0_hat).clamp_min(0.05)) * torch.exp(0.35 * torch.tanh(ic_raw))).clamp(0.25, 25.0)
        D_core = (D_val + 0.65 * lam.clamp_min(0.0)).clamp_min(0.08)
        a_val = phi.a.view(B, *([1] * (t.ndim - 1)))
        b_conf = phi.b.view(B, *([1] * (t.ndim - 1))).clamp_min(0.25)

        alpha_gate = torch.tanh((2.0 - alpha).clamp_min(0.0) / 0.01).pow(6)
        levy_gate = alpha_gate * (lam.clamp_min(0.0) / (0.05 + lam.clamp_min(0.0)))
        a_pos = a_val.clamp_min(0.0)
        w2 = 1.0 - torch.exp(-(1.85 * D_core + 0.85 * b_conf + 0.85 * a_pos) * t_pos)
        w4 = 1.0 - torch.exp(-(1.35 * D_core + 0.60 * b_conf + 0.60 * a_pos) * t_pos)

        asym_gate = b_vec.asym_gate.view(B, *([1] * (t.ndim - 1)))
        c1_ic = 2.0 * beta_ic * mu_ic / self.ell
        kramers_rate = (1.2 * D_core + 0.6 * (-a_val).clamp_min(0.0)) * torch.exp(
            -(a_pos * a_pos) / (2.0 * b_conf * D_core).clamp_min(0.10)
        )
        c1_base = asym_gate * c1_ic * torch.exp(-kramers_rate * t_pos)
        c1_lin = c1_base + (1.0 - torch.exp(-2.0 * t_pos)) * 4.5 * asym_gate * torch.tanh(raw[..., 3:4])

        c2_eq = (a_val * (self.ell ** 2) / D_core).clamp(-25.0, 25.0)
        c2_pde = c2_eq + 8.0 * torch.tanh(raw[..., 4:5])
        c2_quad = (1.0 - w2) * (-beta_ic) + w2 * c2_pde

        beta4_eq = 2.0 * b_conf * (self.ell ** 4) / D_core
        beta_conf = (w4 * beta4_eq * torch.exp(0.35 * torch.tanh(raw[..., 1:2]))).clamp_min(0.05)

        bp_gl = -c1_lin * r_sig_gl - c2_quad * r2_gl + 0.25 * beta_conf * (r2_gl * r2_gl)
        ll_gl = -_cap_confining_energy(bp_gl) + ljac_gl
        m_gl = ll_gl.amax(dim=-1, keepdim=True).detach()
        z_core = torch.exp(m_gl) * torch.exp((ll_gl - m_gl).clamp_min(-80.0)).sum(dim=-1, keepdim=True).clamp_min(1e-30)

        tail_scale_phys = (((D_core + 0.5 * a_val.clamp_min(0.0)) / b_conf).clamp_min(0.05).pow(0.25)).clamp(0.45, 1.15)
        tail_scale = tail_scale_phys * torch.exp(0.18 * torch.tanh(raw[..., -1:])) if self.tail_scale_learnable else tail_scale_phys
        c1_alpha = levy_stable_c1(alpha).clamp_min(0.0)
        time_factor = 1.0 - torch.exp(-(2.5 * b_conf + 1.2) * t_pos)
        ell_scale = torch.exp(-(1.0 + kappa) * torch.log(tail_scale))
        pi0 = ell_scale * lam.clamp_min(0.0) * c1_alpha * alpha_gate * time_factor * (z_core / (alpha * b_conf))
        sr4 = (self.ell / tail_scale.clamp_min(1e-4)) ** 4
        denom_q_gl = ((oms_gl ** 4) + sr4 * (s_gl * s_gl)).clamp_min(1e-24)
        lh_gl = (
            math.log(self.ell)
            + torch.log1p(s_gl)
            + (kappa - 1.0) * torch.log(oms_gl)
            - 0.25 * (1.0 + kappa) * torch.log(denom_q_gl)
            + torch.log(w_gl)
        )
        ll_env0 = _stable_logaddexp_gated(ll_gl, lh_gl, pi0)
        m_env0 = ll_env0.amax(dim=-1, keepdim=True).detach()
        z_env0 = torch.exp(m_env0) * torch.exp((ll_env0 - m_env0).clamp_min(-80.0)).sum(dim=-1, keepdim=True).clamp_min(1e-30)
        q_tail = ((z_env0 - z_core) / z_core).clamp(0.0, 0.65)
        gamma_mod = torch.exp(0.35 * torch.tanh(raw[..., 2:3]))
        pi_tail = (pi0 / (1.0 - q_tail)) * gamma_mod
        return kappa, beta_conf, pi_tail, mu_duff, c2_quad, c1_lin, tail_scale

    def _s_no(
        self,
        u: torch.Tensor,
        t: torch.Tensor,
        b_vec: BranchEncoding,
        b_eff_pre: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if type(self) is CompactifiedGibbsDeepONet:
            tau_pos = self.trunk(u, t)
            tau_neg = self.trunk(-u, t)
            tau_zero = self.trunk(torch.zeros_like(u), t)
            half = self.latent_dim // 2
            ag = b_vec.asym_gate.view(b_vec.b_p0.shape[0], *([1] * (u.ndim - 2)), 1)
            tau_even = 2.5 * (0.5 * (tau_pos[..., :half] + tau_neg[..., :half]) - tau_zero[..., :half])
            tau_odd = 0.5 * (tau_pos[..., half:] - tau_neg[..., half:])
            tau = torch.cat([tau_even, ag * tau_odd], dim=-1)
            if b_eff_pre is None:
                b_eff, _ = self._combine_fast(b_vec, t)
            else:
                b_eff = b_eff_pre
            raw_dot = self.out_scale * (b_eff * tau).sum(dim=-1, keepdim=True) / math.sqrt(self.latent_dim)
            u_sq = (u * u).sum(dim=-1, keepdim=True)
            oms = (1.0 - u_sq).clamp_min(0.0)
            if self.drift_degree_gamma >= 3:
                bound = 11.0
                r_sq_u = u_sq / oms.clamp_min(1e-6).pow(2)
                gate_u = (oms ** 4) / (1.0 + 0.04 * (r_sq_u * r_sq_u))
            else:
                bound = 15.0
                gate_u = oms ** 4
            s_bounded = bound * torch.tanh(raw_dot / bound)
            return gate_u * s_bounded
        tau = self.trunk(u, t)
        b_eff, _ = self.branch.combine_at_time(b_vec, t)
        raw_dot = self.out_scale * (b_eff * tau).sum(dim=-1, keepdim=True) / math.sqrt(self.latent_dim)
        return 15.0 * torch.tanh(raw_dot / 15.0)

    def raw_log_density(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        phi: OperatorInputs,
        b_vec: BranchEncoding | None = None,
        env_params: tuple[torch.Tensor | None, ...] | None = None,
    ) -> torch.Tensor:
        """Compute unnormalized log-density s_tilde(x, t; Phi) on R."""
        if b_vec is None:
            b_vec = self.encode_branch(phi)
        if env_params is None:
            kappa, beta_conf, pi_tail, mu, c2_quad, c1_lin, tail_scale = self._envelope_params_with_scale(b_vec, t, phi)
        elif len(env_params) == 6:
            kappa, beta_conf, pi_tail, mu, c2_quad, c1_lin = env_params
            tail_scale = None
        else:
            kappa, beta_conf, pi_tail, mu, c2_quad, c1_lin, tail_scale = env_params
        u = forward_u(x, mu=mu, ell=self.ell)
        s_no = self._s_no(u, t, b_vec)
        env = log_tail_envelope(
            x,
            kappa=kappa,
            beta_conf=beta_conf,
            pi_tail=pi_tail,
            mu=mu,
            ell=self.ell,
            drift_degree_gamma=self.drift_degree_gamma,
            c2_quad=c2_quad,
            c1_lin=c1_lin,
            tail_scale=tail_scale,
        )
        return s_no + env

    def compute_log_z_and_weights(
        self,
        t_slice: torch.Tensor,
        phi: OperatorInputs,
        b_vec: BranchEncoding | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact whole-space log Z(t; Phi) and cell probabilities P_q on B_1(0).

        Args:
            t_slice: Time tensor of shape (B, K, 1).
        Returns:
            log_z: (B, K, 1)
            cell_probs: (B, K, Q) summing to 1.0 along last dim
        """
        if b_vec is None:
            b_vec = self.encode_branch(phi)
        B, K, _ = t_slice.shape
        Q = self.gl_nodes.shape[0]
        dtype = t_slice.dtype

        u_q = self.gl_nodes.to(dtype=dtype).view(1, 1, Q, 1).expand(B, K, Q, 1)
        t_q = t_slice.unsqueeze(2).expand(B, K, Q, 1)
        u_q64 = self.gl_nodes.view(1, 1, Q, 1).expand(B, K, Q, 1)
        w_q64 = self.gl_weights.view(1, 1, Q, 1)

        if type(self) is CompactifiedGibbsDeepONet:
            b_eff_k, _ = self._combine_fast(b_vec, t_slice)
            s_no_q = self._s_no(u_q, t_q, b_vec, b_eff_pre=b_eff_k.unsqueeze(2))
        else:
            s_no_q = self._s_no(u_q, t_q, b_vec)
        kappa, beta_conf, pi_tail, _, c2_quad, c1_lin, tail_scale = self._envelope_params_with_scale(b_vec, t_slice.unsqueeze(2), phi)
        env_jac_q64 = log_pullback_envelope_and_jacobian(
            u_q64,
            kappa=kappa.to(torch.float64),
            beta_conf=beta_conf.to(torch.float64),
            pi_tail=pi_tail.to(torch.float64),
            ell=self.ell,
            drift_degree_gamma=self.drift_degree_gamma,
            c2_quad=None if c2_quad is None else c2_quad.to(torch.float64),
            c1_lin=None if c1_lin is None else c1_lin.to(torch.float64),
            tail_scale=tail_scale.to(torch.float64) if isinstance(tail_scale, torch.Tensor) else tail_scale,
        )
        log_weighted_q64 = s_no_q.to(torch.float64) + env_jac_q64 + torch.log(w_q64)  # (B, K, Q, 1)
        m_z64 = log_weighted_q64.amax(dim=2, keepdim=True).detach()
        log_z64 = m_z64.squeeze(2) + torch.log(torch.exp((log_weighted_q64 - m_z64).clamp_min(-120.0)).sum(dim=2).clamp_min(1e-300))
        log_z = log_z64.to(dtype=dtype)
        cell_probs = torch.softmax((log_weighted_q64 - m_z64).squeeze(-1), dim=-1).to(dtype=dtype)  # (B, K, Q)
        return log_z, cell_probs

    def log_prob(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        phi: OperatorInputs,
        b_vec: BranchEncoding | None = None,
        log_z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate normalized log p_hat(x, t; Phi) on R.

        Supports x of shape (B, K, M, 1) or (B, K, M, N, 1) with t matching (B, K, 1) or x.shape.
        """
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
        if t.ndim == 3 and x.ndim in (4, 5) and type(self) is CompactifiedGibbsDeepONet:
            k_p, b_p, pi_p, mu_p, c2_p, c1_p, ts_p = self._envelope_params_with_scale(b_vec, t, phi)
            env_params = (
                k_p.view(*k_p.shape[:-1], *([1] * (x.ndim - k_p.ndim)), 1),
                b_p.view(*b_p.shape[:-1], *([1] * (x.ndim - b_p.ndim)), 1),
                pi_p.view(*pi_p.shape[:-1], *([1] * (x.ndim - pi_p.ndim)), 1),
                mu_p.view(*mu_p.shape[:-1], *([1] * (x.ndim - mu_p.ndim)), 1),
                None if c2_p is None else c2_p.view(*c2_p.shape[:-1], *([1] * (x.ndim - c2_p.ndim)), 1),
                None if c1_p is None else c1_p.view(*c1_p.shape[:-1], *([1] * (x.ndim - c1_p.ndim)), 1),
                ts_p.view(*ts_p.shape[:-1], *([1] * (x.ndim - ts_p.ndim)), 1),
            )
        if x.ndim == 4 and t.ndim == 3:
            t_for_eval = t.unsqueeze(2).expand_as(x)
        elif x.ndim == 5 and t.ndim == 3:
            t_for_eval = t.unsqueeze(2).unsqueeze(3).expand_as(x)
        elif x.ndim == 5 and t.ndim == 4:
            t_for_eval = t.unsqueeze(3).expand_as(x)

        if env_params is not None:
            s_raw = self.raw_log_density(x, t_for_eval, phi, b_vec=b_vec, env_params=env_params)
        else:
            s_raw = self.raw_log_density(x, t_for_eval, phi, b_vec=b_vec)
        if log_z.ndim < s_raw.ndim:
            shape = log_z.shape[:-1] + (1,) * (s_raw.ndim - log_z.ndim) + (1,)
            log_z_exp = log_z.view(shape)
        else:
            log_z_exp = log_z
        return s_raw - log_z_exp

    def prob(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        phi: OperatorInputs,
    ) -> torch.Tensor:
        return torch.exp(self.log_prob(x, t, phi))

    @torch.no_grad()
    def sample_bulk_proposal(
        self,
        cell_probs: torch.Tensor,
        n_samples: int,
        mu: torch.Tensor | float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        """Draw shared bulk samples Z_b from the exact cell-wise pushforward quadrature measure.

        Args:
            cell_probs: (B, K, Q) normalized probabilities.
            n_samples: Number of shared bulk samples N2 per (B, K) slice.
            mu: Dynamic center coordinate broadcastable to (B, K, 1, 1).
        Returns:
            bulk_z: (B, K, N2, 1)
            log_bulk_pdf: (B, K, N2, 1) exact density of the proposal at bulk_z
            eval_log_pdf_fn: Callable mapping z of shape (B, K, ..., 1) -> exact proposal log-PDF
        """
        B, K, Q = cell_probs.shape
        dtype = cell_probs.dtype
        probs_det = cell_probs.detach().clamp_min(1e-30)
        probs_det = probs_det / probs_det.sum(dim=-1, keepdim=True)

        q_idx = torch.multinomial(probs_det.reshape(B * K, Q), n_samples, replacement=True).view(B, K, n_samples)
        c_left = self.gl_cell_left.to(dtype=dtype)
        c_right = self.gl_cell_right.to(dtype=dtype)
        w_gl = self.gl_weights.to(dtype=dtype)

        left = c_left[q_idx]
        right = c_right[q_idx]
        u_draw = left + torch.rand_like(left) * (right - left)
        u_draw = u_draw.clamp(-1.0 + 1e-6, 1.0 - 1e-6).unsqueeze(-1)
        if isinstance(mu, torch.Tensor):
            mu_det = mu.detach().to(dtype=dtype)
            mu_draw: torch.Tensor | float = mu_det.view(B, K, 1, 1)
        else:
            mu_det = None
            mu_draw = float(mu)
        bulk_z = inverse_x(u_draw, mu=mu_draw, ell=self.ell)

        def eval_log_pdf_fn(z: torch.Tensor) -> torch.Tensor:
            mu_z: torch.Tensor | float = (
                mu_det.view(B, K, *([1] * (z.ndim - 3)), 1) if mu_det is not None else mu_draw
            )
            u_z = forward_u(z, mu=mu_z, ell=self.ell).squeeze(-1)
            # u_z shape: (B, K, ...)
            flat_u = u_z.reshape(B, K, -1).contiguous()
            idx = torch.searchsorted(c_right[:-1], flat_u, right=False).clamp(0, Q - 1)
            p_q = torch.gather(probs_det, dim=-1, index=idx)
            w_q = w_gl[idx]
            log_pu = (torch.log(p_q.clamp_min(1e-30)) - torch.log(w_q)).view(u_z.shape).unsqueeze(-1)
            return log_pu + log_abs_det_jacobian_u_wrt_x(z, mu=mu_z, ell=self.ell)

        log_bulk_pdf = eval_log_pdf_fn(bulk_z)
        return bulk_z, log_bulk_pdf, eval_log_pdf_fn


class BoxTruncatedGibbsDeepONet(nn.Module):
    """Baseline 2: Hard-box [-L, L] normalized Gibbs-DeepONet (isolates Proposition 1.1 error)."""

    def __init__(
        self,
        num_sensors: int = 64,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim: int = 64,
        fourier_features: int = 32,
        activation: str = "silu",
        box_half_width: float = 4.0,
        t_max: float = 2.0,
        n_quadrature: int = 128,
        num_params: int = 5,
        param_center: tuple[float, ...] = (0.0, 1.0, 0.3, 1.65, 0.25),
        param_scale: tuple[float, ...] = (1.0, 1.0, 0.25, 0.35, 0.25),
    ) -> None:
        super().__init__()
        branch_hidden_dims = branch_hidden_dims or [128, 128, 128]
        trunk_hidden_dims = trunk_hidden_dims or [128, 128, 128]
        self.box_half_width = float(box_half_width)
        self.t_max = float(t_max)
        self.latent_dim = int(latent_dim)

        self.branch = BranchNet(
            num_sensors,
            num_params,
            branch_hidden_dims,
            latent_dim,
            activation=activation,
            param_center=param_center,
            param_scale=param_scale,
        )
        self.trunk = TrunkNet(
            1,
            trunk_hidden_dims,
            latent_dim,
            fourier_features=fourier_features,
            t_max=t_max,
            activation=activation,
            fourier_scale=0.35,
        )
        self.out_scale = nn.Parameter(torch.tensor(0.5))

        nodes, weights, c_left, c_right = gauss_legendre_1d(n_quadrature)
        self.register_buffer("gl_nodes", nodes, persistent=False)
        self.register_buffer("gl_weights", weights, persistent=False)
        self.register_buffer("gl_cell_left", c_left, persistent=False)
        self.register_buffer("gl_cell_right", c_right, persistent=False)

    @staticmethod
    def _combine_fast(enc: BranchEncoding, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast causal gating g(t) = 1 - exp(-3.5 t): g(0)=0 exact IC, g(0.5)=0.826."""
        n_mid = t.ndim - 2
        B = enc.b_p0.shape[0]
        b_p0_exp = enc.b_p0.view(B, *([1] * n_mid), enc.b_p0.shape[-1])
        b_param_exp = enc.b_param.view(B, *([1] * n_mid), enc.b_param.shape[-1])
        t_pos = t.clamp_min(0.0)
        g = 1.0 - torch.exp(-3.5 * t_pos)
        b_eff = b_p0_exp + g * (b_param_exp + b_p0_exp * b_param_exp)
        p_norm_g = g * enc.p_norm.view(B, *([1] * n_mid), enc.p_norm.shape[-1])
        return b_eff, p_norm_g

    def encode_branch(self, phi: OperatorInputs) -> BranchEncoding:
        return self.branch(phi)

    def _s_no(self, x_scaled: torch.Tensor, t: torch.Tensor, b_vec: BranchEncoding) -> torch.Tensor:
        tau = self.trunk(x_scaled, t)
        b_eff, _ = self.branch.combine_at_time(b_vec, t)
        raw_dot = self.out_scale * (b_eff * tau).sum(dim=-1, keepdim=True) / math.sqrt(self.latent_dim)
        return 30.0 * torch.tanh(raw_dot / 30.0)

    def raw_log_density(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        phi: OperatorInputs,
        b_vec: BranchEncoding | None = None,
        env_params: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        if b_vec is None:
            b_vec = self.encode_branch(phi)
        x_scaled = (x / self.box_half_width).clamp(-1.0, 1.0)
        s_in = self._s_no(x_scaled, t, b_vec)
        return torch.where(x.abs() <= self.box_half_width, s_in, torch.full_like(s_in, -1e9))

    def compute_log_z_and_weights(
        self,
        t_slice: torch.Tensor,
        phi: OperatorInputs,
        b_vec: BranchEncoding | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if b_vec is None:
            b_vec = self.encode_branch(phi)
        B, K, _ = t_slice.shape
        Q = self.gl_nodes.shape[0]
        dtype = t_slice.dtype

        x_scaled_q = self.gl_nodes.to(dtype=dtype).view(1, 1, Q, 1).expand(B, K, Q, 1)
        t_q = t_slice.unsqueeze(2).expand(B, K, Q, 1)
        w_x = (self.box_half_width * self.gl_weights.to(dtype=dtype)).view(1, 1, Q, 1)
        s_q = self._s_no(x_scaled_q, t_q, b_vec)
        log_weighted_q = s_q + torch.log(w_x)
        log_z = torch.logsumexp(log_weighted_q, dim=2)
        cell_probs = torch.softmax(log_weighted_q.squeeze(-1), dim=-1)
        return log_z, cell_probs

    def log_prob(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        phi: OperatorInputs,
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
        if x.ndim == 4 and t.ndim == 3:
            t_for_eval = t.unsqueeze(2).expand_as(x)
        elif x.ndim == 5 and t.ndim == 3:
            t_for_eval = t.unsqueeze(2).unsqueeze(3).expand_as(x)
        elif x.ndim == 5 and t.ndim == 4:
            t_for_eval = t.unsqueeze(3).expand_as(x)

        s_raw = self.raw_log_density(x, t_for_eval, phi, b_vec=b_vec)
        if log_z.ndim < s_raw.ndim:
            shape = log_z.shape[:-1] + (1,) * (s_raw.ndim - log_z.ndim) + (1,)
            log_z_exp = log_z.view(shape)
        else:
            log_z_exp = log_z
        return s_raw - log_z_exp

    def prob(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        phi: OperatorInputs,
    ) -> torch.Tensor:
        lp = self.log_prob(x, t, phi)
        return torch.where(x.abs() <= self.box_half_width, torch.exp(lp), torch.zeros_like(lp))

    @torch.no_grad()
    def sample_bulk_proposal(
        self,
        cell_probs: torch.Tensor,
        n_samples: int,
        mu: torch.Tensor | float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        """Draw bulk samples uniformly inside truncated box [-L, L] matching GL cells."""
        B, K, Q = cell_probs.shape
        dtype = cell_probs.dtype
        probs_det = cell_probs.detach().clamp_min(1e-30)
        probs_det = probs_det / probs_det.sum(dim=-1, keepdim=True)

        q_idx = torch.multinomial(probs_det.reshape(B * K, Q), n_samples, replacement=True).view(B, K, n_samples)
        c_left = self.gl_cell_left.to(dtype=dtype)
        c_right = self.gl_cell_right.to(dtype=dtype)
        w_gl = self.gl_weights.to(dtype=dtype)

        left = c_left[q_idx]
        right = c_right[q_idx]
        u_draw = left + torch.rand_like(left) * (right - left)
        bulk_z = (u_draw * self.box_half_width).unsqueeze(-1)

        def eval_log_pdf_fn(z: torch.Tensor) -> torch.Tensor:
            u_z = (z / self.box_half_width).squeeze(-1)
            in_box = u_z.abs() <= 1.0
            u_clamped = u_z.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
            flat_u = u_clamped.reshape(B, K, -1).contiguous()
            idx = torch.searchsorted(c_right[:-1], flat_u, right=False).clamp(0, Q - 1)
            p_q = torch.gather(probs_det, dim=-1, index=idx)
            w_q = w_gl[idx] * self.box_half_width
            log_pz = (torch.log(p_q.clamp_min(1e-30)) - torch.log(w_q)).view(u_z.shape).unsqueeze(-1)
            return torch.where(in_box.unsqueeze(-1), log_pz, torch.full_like(log_pz, -1e9))

        log_bulk_pdf = eval_log_pdf_fn(bulk_z)
        return bulk_z, log_bulk_pdf, eval_log_pdf_fn


class SoftPenaltyPIDeepONet(nn.Module):
    """Baseline 1: Vanilla unconstrained PI-DeepONet trained with soft positivity & mass penalties."""

    def __init__(
        self,
        num_sensors: int = 64,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim: int = 64,
        fourier_features: int = 32,
        activation: str = "silu",
        coord_scale: float = 4.0,
        t_max: float = 2.0,
        num_params: int = 5,
        param_center: tuple[float, ...] = (0.0, 1.0, 0.3, 1.65, 0.25),
        param_scale: tuple[float, ...] = (1.0, 1.0, 0.25, 0.35, 0.25),
    ) -> None:
        super().__init__()
        branch_hidden_dims = branch_hidden_dims or [128, 128, 128]
        trunk_hidden_dims = trunk_hidden_dims or [128, 128, 128]
        self.coord_scale = float(coord_scale)
        self.latent_dim = int(latent_dim)
        self.branch = BranchNet(
            num_sensors,
            num_params,
            branch_hidden_dims,
            latent_dim,
            activation=activation,
            param_center=param_center,
            param_scale=param_scale,
        )
        self.trunk = TrunkNet(1, trunk_hidden_dims, latent_dim, fourier_features=fourier_features, t_max=t_max, activation=activation)
        self.bias = nn.Parameter(torch.tensor(0.0))

    @staticmethod
    def _combine_fast(enc: BranchEncoding, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast causal gating g(t) = 1 - exp(-3.5 t): g(0)=0 exact IC, g(0.5)=0.826."""
        n_mid = t.ndim - 2
        B = enc.b_p0.shape[0]
        b_p0_exp = enc.b_p0.view(B, *([1] * n_mid), enc.b_p0.shape[-1])
        b_param_exp = enc.b_param.view(B, *([1] * n_mid), enc.b_param.shape[-1])
        t_pos = t.clamp_min(0.0)
        g = 1.0 - torch.exp(-3.5 * t_pos)
        b_eff = b_p0_exp + g * (b_param_exp + b_p0_exp * b_param_exp)
        p_norm_g = g * enc.p_norm.view(B, *([1] * n_mid), enc.p_norm.shape[-1])
        return b_eff, p_norm_g

    def encode_branch(self, phi: OperatorInputs) -> BranchEncoding:
        return self.branch(phi)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        phi: OperatorInputs,
        b_vec: BranchEncoding | None = None,
    ) -> torch.Tensor:
        if b_vec is None:
            b_vec = self.encode_branch(phi)
        x_scaled = x / self.coord_scale
        tau = self.trunk(x_scaled, t)
        b_eff, _ = self.branch.combine_at_time(b_vec, t)
        return (b_eff * tau).sum(dim=-1, keepdim=True) / math.sqrt(self.latent_dim) + self.bias

    def prob(self, x: torch.Tensor, t: torch.Tensor, phi: OperatorInputs) -> torch.Tensor:
        t_for_eval = t
        if x.ndim == 4 and t.ndim == 3:
            t_for_eval = t.unsqueeze(2).expand_as(x)
        return self.forward(x, t_for_eval, phi)
