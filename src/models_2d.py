"""2D Architecture A: Polar-Compactified Tail-Matched Gibbs-DeepONet on R^2 and 2D Log-PIDE Training."""

from __future__ import annotations

import math
from typing import Callable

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
    log_pullback_envelope_and_jacobian,
    log_tail_envelope,
)
from src.coupling_flow import (
    NDOperatorInputs,
    compute_nd_effective_diffusion,
    estimate_nd_nonlocal_mis,
    nd_levy_stable_c,
    ring_coupled_drift_and_div,
)
from src.models import TrunkNet, _make_mlp
from src.utils import composite_gauss_legendre_1d


def radial_polar_quadrature_2d(
    n_rad: int = 42,
    n_ang: int = 32,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build boundary-graded polar Gauss-Legendre x midpoint quadrature on B_1(0) subset R^2.

    Returns:
        u_nodes: (Q, 2) quadrature points inside B_1(0)
        weights_polar: (Q,) polar weights (r_u * w_r * w_theta) for area element r_u dr_u dtheta
        r_nodes: (N_r,) distinct radial radii in (0, 1)
        theta_nodes: (N_theta,) distinct angles in [0, 2pi)
        r_left: (N_r,) radial cell left edges
        r_right: (N_r,) radial cell right edges
        w_r_only: (N_r,) radial 1D quadrature weights summing to 1.0
    """
    # Map composite GL from [-1, 1] onto (0, 1) with clustering near r_u -> 1^-
    edges_01 = (0.0, 0.35, 0.65, 0.85, 0.96, 0.992, 0.999, 1.0)
    n_seg = len(edges_01) - 1
    per_seg = max(2, int(round(n_rad / n_seg)))
    base_n, base_w = np.polynomial.legendre.leggauss(per_seg)
    r_list, wr_list = [], []
    for a_i, b_i in zip(edges_01[:-1], edges_01[1:]):
        mid = 0.5 * (a_i + b_i)
        half = 0.5 * (b_i - a_i)
        r_list.append(mid + half * base_n)
        wr_list.append(half * base_w)
    r_np = np.concatenate(r_list)
    wr_np = np.concatenate(wr_list)
    r_right_np = np.cumsum(wr_np)
    r_right_np[-1] = 1.0
    r_left_np = np.empty_like(r_right_np)
    r_left_np[0] = 0.0
    r_left_np[1:] = r_right_np[:-1]

    dtheta = 2.0 * math.pi / float(n_ang)
    theta_np = (np.arange(n_ang, dtype=np.float64) + 0.5) * dtheta
    cos_t = np.cos(theta_np)
    sin_t = np.sin(theta_np)

    # Outer product (N_r, N_theta) -> flattened (Q = N_r * N_theta)
    rr = r_np[:, None]
    u1 = (rr * cos_t[None, :]).reshape(-1)
    u2 = (rr * sin_t[None, :]).reshape(-1)
    w_pol = np.broadcast_to(rr * wr_np[:, None] * dtheta, (len(r_np), n_ang)).reshape(-1).copy()

    return (
        torch.tensor(np.stack([u1, u2], axis=-1), device=device, dtype=dtype),
        torch.tensor(w_pol, device=device, dtype=dtype),
        torch.tensor(r_np, device=device, dtype=dtype),
        torch.tensor(theta_np, device=device, dtype=dtype),
        torch.tensor(r_left_np, device=device, dtype=dtype),
        torch.tensor(r_right_np, device=device, dtype=dtype),
        torch.tensor(wr_np, device=device, dtype=dtype),
    )


class Compactified2DGibbsDeepONet(nn.Module):
    """2D Architecture A: Polar Stereographic Compactified Tail-Matched Gibbs-DeepONet on R^2."""

    def __init__(
        self,
        num_sensors_per_axis: int = 8,
        sensor_half_width: float = 3.5,
        num_params: int = 6,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim: int = 48,
        fourier_features: int = 16,
        activation: str = "silu",
        ell: float = 2.0,
        drift_degree_gamma: int = 3,
        t_max: float = 1.5,
        n_rad: int = 42,
        n_ang: int = 32,
    ) -> None:
        super().__init__()
        branch_hidden_dims = branch_hidden_dims or [64, 64]
        trunk_hidden_dims = trunk_hidden_dims or [64, 64]
        self.dim = 2
        self.num_sensors_per_axis = int(num_sensors_per_axis)
        self.num_sensors = self.num_sensors_per_axis ** 2
        self.sensor_half_width = float(sensor_half_width)
        self.num_params = int(num_params)
        self.latent_dim = int(latent_dim)
        self.ell = float(ell)
        self.drift_degree_gamma = int(drift_degree_gamma)
        self.t_max = float(t_max)

        # 2D sensor grid on [-sensor_half_width, sensor_half_width]^2
        ax = torch.linspace(-self.sensor_half_width, self.sensor_half_width, self.num_sensors_per_axis)
        gx, gy = torch.meshgrid(ax, ax, indexing="ij")
        self.register_buffer("sensor_coords", torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1), persistent=False)

        # Parameter standardization covering 2D nonlinear coupled Duffing & OU ranges
        self.register_buffer("param_center", torch.tensor([0.20, 0.40, 0.85, 0.175, 1.65, 0.25], dtype=torch.float32))
        self.register_buffer("param_scale", torch.tensor([0.65, 0.25, 0.45, 0.08, 0.30, 0.20], dtype=torch.float32))

        self.p0_net = _make_mlp(2 * self.num_sensors + 4, branch_hidden_dims, latent_dim, activation=activation)
        self.param_net = _make_mlp(num_params, branch_hidden_dims, latent_dim, activation=activation)
        self.time_fusion = _make_mlp(2 * latent_dim + num_params + 1, [latent_dim], latent_dim, activation=activation)
        with torch.no_grad():
            nn.init.zeros_(self.time_fusion[-1].weight)
            nn.init.zeros_(self.time_fusion[-1].bias)

        self.trunk = TrunkNet(
            coord_dim=2,
            hidden_dims=trunk_hidden_dims,
            latent_dim=latent_dim,
            fourier_features=fourier_features,
            t_max=t_max,
            activation=activation,
            fourier_scale=0.45,
        )
        self.out_scale = nn.Parameter(torch.tensor(0.55))
        self.tail_head = _make_mlp(latent_dim + num_params + 1, [64, 32], 5, activation=activation)
        with torch.no_grad():
            nn.init.normal_(self.tail_head[-1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.tail_head[-1].bias)

        u_q, w_q, r_n, th_n, r_l, r_r, wr_1d = radial_polar_quadrature_2d(
            n_rad=n_rad, n_ang=n_ang, dtype=torch.float64
        )
        self.register_buffer("gl_u", u_q, persistent=False)
        self.register_buffer("gl_w_polar", w_q, persistent=False)
        self.register_buffer("r_nodes", r_n, persistent=False)
        self.register_buffer("theta_nodes", th_n, persistent=False)
        self.register_buffer("r_left", r_l, persistent=False)
        self.register_buffer("r_right", r_r, persistent=False)
        self.register_buffer("wr_1d", wr_1d, persistent=False)
        self.n_rad = int(r_n.shape[0])
        self.n_ang = int(th_n.shape[0])

    def _eval_p0_sensors(self, phi: NDOperatorInputs) -> torch.Tensor:
        sc = self.sensor_coords.to(dtype=phi.m0.dtype)  # (S, 2)
        m0 = phi.m0.unsqueeze(1)  # (B, 1, 2)
        s0 = phi.s0.clamp_min(1e-3).unsqueeze(1)  # (B, 1, 2)
        diff = (sc.unsqueeze(0) - m0) / s0
        log_p = -math.log(2.0 * math.pi) - torch.log(s0).sum(dim=-1) - 0.5 * (diff * diff).sum(dim=-1)
        return torch.exp(log_p)  # (B, S)

    def encode_branch(self, phi: NDOperatorInputs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dtype = phi.params.dtype
        p_norm = (phi.params - self.param_center.to(dtype=dtype)) / self.param_scale.to(dtype=dtype)
        p0_s = self._eval_p0_sensors(phi)
        log_p0 = 0.2 * torch.log(p0_s.clamp_min(1e-6))
        ic_raw = torch.cat([phi.m0, torch.log(phi.s0.clamp_min(1e-3))], dim=-1)
        b_p0 = self.p0_net(torch.cat([p0_s, log_p0, ic_raw], dim=-1))
        b_param = self.param_net(p_norm)
        return b_p0, b_param, p_norm

    def _combine_fast(
        self,
        b_vec: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_p0, b_param, p_norm = b_vec
        B = b_p0.shape[0]
        n_mid = t.ndim - 2
        target_prefix = t.shape[:-1]
        b_p0_exp = b_p0.view(B, *([1] * n_mid), self.latent_dim).expand(*target_prefix, self.latent_dim)
        b_p_exp = b_param.view(B, *([1] * n_mid), self.latent_dim).expand(*target_prefix, self.latent_dim)
        p_norm_exp = p_norm.view(B, *([1] * n_mid), self.num_params).expand(*target_prefix, self.num_params)
        t_pos = t.clamp_min(0.0)
        t_norm = 2.0 * (t_pos / self.t_max) - 1.0
        g = 1.0 - torch.exp(-3.5 * t_pos)
        delta_b = self.time_fusion(torch.cat([b_p0_exp, b_p_exp, p_norm_exp, t_norm], dim=-1))
        b_eff = b_p0_exp + g * (b_p_exp + b_p0_exp * b_p_exp + delta_b)
        p_norm_g = g * p_norm_exp
        return b_eff, p_norm_g

    def _envelope_params(
        self,
        b_vec: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        t: torch.Tensor,
        phi: NDOperatorInputs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b_eff, p_norm_g = self._combine_fast(b_vec, t)
        target_prefix = t.shape[:-1]
        t_pos = t.clamp_min(0.0)
        t_norm = 2.0 * (t_pos / self.t_max) - 1.0
        raw = self.tail_head(torch.cat([b_eff, p_norm_g, t_norm], dim=-1))

        B = phi.params.shape[0]
        view_sc = (B,) + (1,) * (t.ndim - 2) + (1,)
        a_v = phi.a.view(*view_sc)
        c_v = phi.c_couple.view(*view_sc).clamp_min(0.0)
        b_conf = phi.b_nl.view(*view_sc).clamp_min(0.25)
        D_val = phi.D.view(*view_sc).clamp_min(0.05)
        alpha = phi.alpha.view(*view_sc)
        lam = phi.lambda_jump.view(*view_sc).clamp_min(0.0)

        kappa = (alpha + float(self.drift_degree_gamma - 1)).clamp_min(1.05)
        D_core = (D_val + 0.65 * lam).clamp_min(0.08)
        a_pos = a_v.clamp_min(0.0)
        m0_exp = phi.m0.view(B, *([1] * (t.ndim - 2)), 2).expand(*target_prefix, 2)
        s0_sq = (phi.s0 * phi.s0).mean(dim=-1, keepdim=True).view(*view_sc).clamp_min(0.05)

        beta_ic = (0.5 * (self.ell ** 2) / s0_sq).clamp(0.25, 25.0)
        w2 = 1.0 - torch.exp(-(1.85 * D_core + 0.85 * b_conf + 0.85 * a_pos) * t_pos)
        w4 = 1.0 - torch.exp(-(1.35 * D_core + 0.60 * b_conf + 0.60 * a_pos) * t_pos)

        c2_eq = ((a_v - 0.5 * c_v) * (self.ell ** 2) / D_core).clamp(-20.0, 20.0)
        c2_pde = c2_eq + 5.0 * torch.tanh(raw[..., 0:1])
        c2_quad = (1.0 - w2) * (-beta_ic) + w2 * c2_pde

        beta4_eq = 2.0 * b_conf * (self.ell ** 4) / D_core
        beta_conf = (w4 * beta4_eq * torch.exp(0.35 * torch.tanh(raw[..., 1:2]))).clamp_min(0.05)

        c1_ic = 2.0 * beta_ic * m0_exp / self.ell
        c1_lin = c1_ic * torch.exp(-(1.5 * D_core + 0.8 * b_conf) * t_pos) + (1.0 - torch.exp(-2.0 * t_pos)) * 1.5 * raw[..., 2:4].tanh()

        alpha_gate = torch.tanh((2.0 - alpha).clamp_min(0.0) / 0.01).pow(6)
        tail_scale_phys = (((D_core + 0.5 * a_pos) / (2.0 * b_conf)).clamp_min(0.03).pow(0.25)).clamp(0.40, 1.15)
        tail_scale = (tail_scale_phys * torch.exp(0.18 * torch.tanh(raw[..., 4:5]))).clamp(0.40, 1.35)

        # Polar z_core estimate on 2D ball for proper CKM prefactor scaling
        r_gl = self.r_nodes.to(dtype=t.dtype)
        s_gl = r_gl * r_gl
        oms_gl = (1.0 - s_gl).clamp_min(1e-12)
        r2_gl = (s_gl / (oms_gl * oms_gl)).clamp_max(1e6)
        ljac_r = math.log(2.0 * math.pi) + 2.0 * math.log(self.ell) + torch.log(r_gl) + torch.log1p(s_gl) - 3.0 * torch.log(oms_gl) + torch.log(self.wr_1d.to(dtype=t.dtype))
        bp_r = -c2_quad * r2_gl + 0.25 * beta_conf * (r2_gl * r2_gl)
        ll_r = -_cap_confining_energy(bp_r) + ljac_r
        m_r = ll_r.amax(dim=-1, keepdim=True).detach()
        z_core = torch.exp(m_r) * torch.exp((ll_r - m_r).clamp_min(-80.0)).sum(dim=-1, keepdim=True).clamp_min(1e-30)

        c_da = nd_levy_stable_c(alpha, 2).clamp_min(0.0)
        time_factor = 1.0 - torch.exp(-(2.5 * b_conf + 1.2) * t_pos)
        ell_scale = torch.exp(-(2.0 + kappa) * torch.log(tail_scale))
        pi0 = ell_scale * lam * c_da * alpha_gate * time_factor * (z_core / (alpha * b_conf))
        pi_tail = pi0 * torch.exp(0.35 * torch.tanh(raw[..., 4:5]))
        mu_zero = torch.zeros_like(m0_exp)
        return kappa, beta_conf, pi_tail, mu_zero, c2_quad, c1_lin, tail_scale

    def _s_no(
        self,
        u: torch.Tensor,
        t: torch.Tensor,
        b_vec: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        b_eff_pre: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tau = self.trunk(u, t)
        tau_zero = self.trunk(torch.zeros_like(u), t)
        tau_c = 2.0 * (tau - tau_zero)
        if b_eff_pre is None:
            b_eff, _ = self._combine_fast(b_vec, t)
        else:
            b_eff = b_eff_pre
        raw_dot = self.out_scale * (b_eff * tau_c).sum(dim=-1, keepdim=True) / math.sqrt(self.latent_dim)
        u_sq = (u * u).sum(dim=-1, keepdim=True)
        oms = (1.0 - u_sq).clamp_min(0.0)
        r_sq_u = u_sq / oms.clamp_min(1e-6).pow(2)
        gate_u = (oms ** 4) / (1.0 + 0.04 * (r_sq_u * r_sq_u))
        return gate_u * (10.0 * torch.tanh(raw_dot / 10.0))

    def raw_log_density(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        phi: NDOperatorInputs,
        b_vec: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        env_params: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        if b_vec is None:
            b_vec = self.encode_branch(phi)
        if env_params is None:
            env_params = self._envelope_params(b_vec, t, phi)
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
        phi: NDOperatorInputs,
        b_vec: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if b_vec is None:
            b_vec = self.encode_branch(phi)
        B, K, _ = t_slice.shape
        Q = self.gl_u.shape[0]
        dtype = t_slice.dtype

        u_q = self.gl_u.to(dtype=dtype).view(1, 1, Q, 2).expand(B, K, Q, 2)
        t_q = t_slice.unsqueeze(2).expand(B, K, Q, 1)
        u_q64 = self.gl_u.view(1, 1, Q, 2).expand(B, K, Q, 2)
        w_q64 = self.gl_w_polar.view(1, 1, Q, 1)

        b_eff_k, _ = self._combine_fast(b_vec, t_slice)
        s_no_q = self._s_no(u_q, t_q, b_vec, b_eff_pre=b_eff_k.unsqueeze(2))
        kappa, beta_conf, pi_tail, _, c2_quad, c1_lin, tail_scale = self._envelope_params(b_vec, t_slice, phi)
        env_jac_q64 = log_pullback_envelope_and_jacobian(
            u_q64,
            kappa=kappa.unsqueeze(2).to(torch.float64),
            beta_conf=beta_conf.unsqueeze(2).to(torch.float64),
            pi_tail=pi_tail.unsqueeze(2).to(torch.float64),
            ell=self.ell,
            drift_degree_gamma=self.drift_degree_gamma,
            c2_quad=c2_quad.unsqueeze(2).to(torch.float64),
            c1_lin=c1_lin.unsqueeze(2).to(torch.float64),
            tail_scale=tail_scale.unsqueeze(2).to(torch.float64),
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
        phi: NDOperatorInputs,
        b_vec: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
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

        t_slice_base = t[:, :, 0, :] if t.ndim == 4 else (t[:, :, 0, 0, :] if t.ndim == 5 else (t.unsqueeze(1) if t.ndim == 2 else t))
        ep_k = self._envelope_params(b_vec, t_slice_base, phi)
        n_ex = x.ndim - t_slice_base.ndim
        env_params = tuple(p.view(*p.shape[:-1], *([1] * n_ex), p.shape[-1]) for p in ep_k)

        if x.ndim == 4 and t.ndim == 3:
            t_for_eval = t.unsqueeze(2).expand(*x.shape[:-1], 1)
        elif x.ndim == 5 and t.ndim == 3:
            t_for_eval = t.unsqueeze(2).unsqueeze(3).expand(*x.shape[:-1], 1)
        elif x.ndim == 5 and t.ndim == 4:
            t_for_eval = t.unsqueeze(3).expand(*x.shape[:-1], 1)
        elif t.ndim == 2:
            t_for_eval = t.unsqueeze(1).expand(*x.shape[:-1], 1)
        else:
            t_for_eval = t if t.shape[:-1] == x.shape[:-1] else t.unsqueeze(2).expand(*x.shape[:-1], 1)

        s_raw = self.raw_log_density(x, t_for_eval, phi, b_vec=b_vec, env_params=env_params)
        if log_z.ndim < s_raw.ndim:
            log_z_exp = log_z.view(*log_z.shape[:-1], *([1] * (s_raw.ndim - log_z.ndim)), 1)
        else:
            log_z_exp = log_z
        return s_raw - log_z_exp

    def prob(self, x: torch.Tensor, t: torch.Tensor, phi: NDOperatorInputs) -> torch.Tensor:
        return torch.exp(self.log_prob(x, t, phi))

    @torch.no_grad()
    def sample_bulk_proposal(
        self,
        cell_probs: torch.Tensor,
        n_samples: int,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        """Sample shared 2D bulk points Z_b from polar quadrature cells with exact proposal density."""
        B, K, Q = cell_probs.shape
        dtype = cell_probs.dtype
        probs_det = cell_probs.detach().clamp_min(1e-30)
        probs_det = probs_det / probs_det.sum(dim=-1, keepdim=True)

        q_idx = torch.multinomial(probs_det.reshape(B * K, Q), n_samples, replacement=True).view(B, K, n_samples)
        r_idx = torch.div(q_idx, self.n_ang, rounding_mode="floor")
        a_idx = q_idx % self.n_ang

        r_l = self.r_left.to(dtype=dtype)[r_idx]
        r_r = self.r_right.to(dtype=dtype)[r_idx]
        wr = self.wr_1d.to(dtype=dtype)
        dtheta = 2.0 * math.pi / float(self.n_ang)

        u_rad = (r_l + torch.rand_like(r_l) * (r_r - r_l)).clamp(1e-6, 1.0 - 1e-6)
        ang = (a_idx.to(dtype=dtype) + torch.rand_like(r_l)) * dtheta
        u_draw = torch.stack([u_rad * torch.cos(ang), u_rad * torch.sin(ang)], dim=-1)
        bulk_z = inverse_x(u_draw, mu=0.0, ell=self.ell)

        r_right_dev = self.r_right.to(dtype=dtype)

        def eval_log_pdf_fn(z: torch.Tensor) -> torch.Tensor:
            u_z = forward_u(z, mu=0.0, ell=self.ell)
            r_u = u_z.norm(dim=-1).clamp(1e-6, 1.0 - 1e-6)
            ang_u = torch.remainder(torch.atan2(u_z[..., 1], u_z[..., 0]), 2.0 * math.pi)
            ri = torch.searchsorted(r_right_dev[:-1], r_u.reshape(B, K, -1).contiguous(), right=False).clamp(0, self.n_rad - 1)
            ai = torch.floor(ang_u.reshape(B, K, -1) / dtheta).to(torch.long).clamp(0, self.n_ang - 1)
            qi = ri * self.n_ang + ai
            p_q = torch.gather(probs_det, dim=-1, index=qi).view_as(r_u)
            cell_area = r_u * wr[ri.view_as(r_u)] * dtheta
            log_pu = (torch.log(p_q.clamp_min(1e-30)) - torch.log(cell_area.clamp_min(1e-24))).unsqueeze(-1)
            return log_pu + log_abs_det_jacobian_u_wrt_x(z, mu=0.0, ell=self.ell)

        log_bulk_pdf = eval_log_pdf_fn(bulk_z)
        return bulk_z, log_bulk_pdf, eval_log_pdf_fn


def compute_2d_log_pide_residual(
    model: Compactified2DGibbsDeepONet,
    x: torch.Tensor,
    t_slice: torch.Tensor,
    phi: NDOperatorInputs,
    eps: float = 0.05,
    n_local: int = 16,
    n_bulk: int = 24,
    omega: float = 0.5,
) -> torch.Tensor:
    """Compute Gauge-Centered 2D Log-PIDE residual with exact Hessian trace and 2D Dual-Defensive MIS."""
    x_req = x if x.requires_grad else x.detach().requires_grad_(True)
    t_req = t_slice if t_slice.requires_grad else t_slice.detach().requires_grad_(True)

    b_vec = model.encode_branch(phi)
    log_z, _ = model.compute_log_z_and_weights(t_req, phi, b_vec=b_vec)

    t_exp = t_req.unsqueeze(2).expand(*x_req.shape[:-1], 1)
    s_raw = model.raw_log_density(x_req, t_exp, phi, b_vec=b_vec)

    ds_dt = torch.autograd.grad(s_raw.sum(), t_exp, create_graph=True)[0]
    d_log_z_dt = torch.autograd.grad(log_z.sum(), t_req, create_graph=True)[0] if log_z.requires_grad else torch.zeros_like(log_z)
    dt_ell = ds_dt - d_log_z_dt.unsqueeze(2)

    grad_x = torch.autograd.grad(s_raw.sum(), x_req, create_graph=True)[0]
    g0 = torch.autograd.grad(grad_x[..., 0].sum(), x_req, create_graph=True, retain_graph=True)[0][..., 0:1]
    g1 = torch.autograd.grad(grad_x[..., 1].sum(), x_req, create_graph=True)[0][..., 1:2]
    lap_ell = g0 + g1
    grad_sq = (grad_x * grad_x).sum(dim=-1, keepdim=True)

    f_val, div_f = ring_coupled_drift_and_div(x_req, phi)
    B = phi.params.shape[0]
    D_v = phi.D.view(B, 1, 1, 1)
    alpha = phi.alpha.view(B, 1, 1, 1)
    lam = phi.lambda_jump.view(B, 1, 1, 1)
    D_eff = compute_nd_effective_diffusion(D_v, alpha, lam, eps=eps, d=2)

    local_res = dt_ell + div_f + (f_val * grad_x).sum(dim=-1, keepdim=True) - 0.5 * D_eff * (lap_ell + grad_sq)

    has_jumps = bool(((lam > 0.0) & (alpha < 2.0)).any().item())
    if has_jumps:
        t_det = t_req.detach()
        x_det = x_req.detach()
        log_z_det, cell_probs_det = model.compute_log_z_and_weights(t_det, phi, b_vec=b_vec)
        log_px_nl = model.raw_log_density(x_det, t_det.unsqueeze(2).expand(*x_det.shape[:-1], 1), phi, b_vec=b_vec) - log_z_det.unsqueeze(2)
        bulk_z, log_bulk_prop_z, eval_bulk_fn = model.sample_bulk_proposal(cell_probs_det, n_bulk)
        log_p_bulk_z = model.log_prob(bulk_z, t_det, phi, b_vec=b_vec, log_z=log_z_det)

        def log_p_loc_fn(z_loc: torch.Tensor) -> torch.Tensor:
            return model.log_prob(z_loc, t_det, phi, b_vec=b_vec, log_z=log_z_det)

        nl_term = estimate_nd_nonlocal_mis(
            log_p_fn=log_p_loc_fn,
            x=x_det,
            log_px=log_px_nl,
            alpha=alpha,
            lambda_jump=lam,
            eps=eps,
            d=2,
            bulk_z=bulk_z,
            log_bulk_proposal_z=log_bulk_prop_z,
            log_p_bulk_z=log_p_bulk_z,
            n_local=n_local,
            omega=omega,
            antithetic=True,
            mode="mis",
            log_bulk_proposal_fn=eval_bulk_fn,
        )
        return local_res - nl_term
    return local_res


def compute_2d_ic_loss(
    model: Compactified2DGibbsDeepONet,
    x_ic: torch.Tensor,
    log_p0_ic: torch.Tensor,
    p0_ic: torch.Tensor,
    phi: NDOperatorInputs,
) -> torch.Tensor:
    B = x_ic.shape[0]
    t0 = torch.zeros(B, 1, 1, device=x_ic.device, dtype=x_ic.dtype)
    log_phat0 = model.log_prob(x_ic.unsqueeze(1), t0, phi).squeeze(1)
    log_diff_sq = (log_phat0 - log_p0_ic).pow(2)
    return 0.5 * log_diff_sq.mean() + 0.5 * ((torch.exp(log_p0_ic.clamp_max(10.0)) + 0.05) * log_diff_sq).mean()
