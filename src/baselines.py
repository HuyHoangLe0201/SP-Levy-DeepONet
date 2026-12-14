"""Literature baselines for Proposition 1.2 & runtime speedup comparisons.

Implements:
- GMDOperator (PAPS-style Gaussian Mixture Density Operator, arXiv:2604.06001)
- GaussianBaseFlowOperator (Transition-CNF-style Gaussian-base Coupling/Radial Flow, arXiv:2606.09434)
- SingleInstanceLogPINN (Single-instance symmetric Levy Log-PIDE solver representing Score-fPINN, arXiv:2406.11676)
"""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.compactification import (
    forward_u,
    inverse_x,
    log_abs_det_jacobian_u_wrt_x,
    log_pullback_envelope_and_jacobian,
    log_tail_envelope,
)
from src.levy_quadrature import levy_stable_c1
from src.models import BranchEncoding, BranchNet, OperatorInputs, TrunkNet, _make_mlp
from src.utils import composite_gauss_legendre_1d, gauss_legendre_1d


def _safe_logaddexp_1d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Float32 2nd-order safe logaddexp avoiding C++ LogaddexpBackward0 exp(|b-a|>88.7) -> NaN."""
    m = torch.maximum(a, b).detach()
    ea = torch.exp((a - m).clamp_min(-80.0))
    eb = torch.exp((b - m).clamp_min(-80.0))
    return m + torch.log((ea + eb).clamp_min(1e-38))


def _resolve_t_slice(t: torch.Tensor) -> torch.Tensor:
    if t.ndim == 4:
        return t[:, :, 0, :]
    if t.ndim == 5:
        return t[:, :, 0, 0, :]
    if t.ndim == 2:
        return t.unsqueeze(1)
    return t


class GMDOperator(nn.Module):
    """PAPS-style Gaussian Mixture Density Operator (Wang et al., 2026).

    Maintains exact positivity and whole-space mass conservation (Z(t) == 1)
    using M_comp learned Gaussian components modulated causally by BranchNet + time.
    Per Proposition 1.2, every finite GMD decays super-exponentially O(exp(-c*x^2)).
    """

    def __init__(
        self,
        num_sensors: int = 64,
        num_params: int = 5,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim: int = 48,
        n_components: int = 12,
        activation: str = "silu",
        t_max: float = 2.0,
        param_center: tuple[float, ...] = (0.0, 1.0, 0.3, 1.65, 0.25),
        param_scale: tuple[float, ...] = (1.0, 1.0, 0.25, 0.35, 0.25),
    ) -> None:
        super().__init__()
        branch_hidden_dims = branch_hidden_dims or [80, 80]
        trunk_hidden_dims = trunk_hidden_dims or [80, 80]
        self.num_params = int(num_params)
        self.latent_dim = int(latent_dim)
        self.n_components = int(n_components)
        self.t_max = float(t_max)

        self.branch = BranchNet(
            num_sensors=num_sensors,
            num_params=num_params,
            hidden_dims=branch_hidden_dims,
            latent_dim=latent_dim,
            activation=activation,
            param_center=param_center,
            param_scale=param_scale,
        )
        # Causal t=0 head depends strictly on b_p0
        self.ic_head = _make_mlp(latent_dim, trunk_hidden_dims, 3 * self.n_components, activation=activation)
        # Evolutionary head for t > 0 conditioned on branch encoding, normalized PDE params, and t
        self.pde_head = _make_mlp(latent_dim + num_params + 1, trunk_hidden_dims, 3 * self.n_components, activation=activation)
        self._cached_bulk: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def encode_branch(self, phi: OperatorInputs) -> BranchEncoding:
        return self.branch(phi)

    def _mixture_params(
        self,
        b_vec: BranchEncoding,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (log_weights, means, sigmas) of shape (..., n_components)."""
        B = b_vec.b_p0.shape[0]
        n_mid = t.ndim - 2
        t_pos = t.clamp_min(0.0)
        t_norm = 2.0 * (t / self.t_max) - 1.0
        b_p0_exp = b_vec.b_p0.view(B, *([1] * n_mid), self.latent_dim).expand(*t.shape[:-1], self.latent_dim)

        ic_raw = self.ic_head(b_p0_exp)
        b_eff, p_norm_g = self.branch.combine_at_time(b_vec, t)
        b_eff_exp = b_eff.expand(*t.shape[:-1], self.latent_dim)
        p_norm_exp = p_norm_g.expand(*t.shape[:-1], self.num_params)
        pde_raw = self.pde_head(torch.cat([b_eff_exp, p_norm_exp, t_norm], dim=-1))

        w_t = t_pos / (0.25 + t_pos)
        raw = (1.0 - w_t) * ic_raw + w_t * pde_raw
        M = self.n_components
        log_weights = F.log_softmax(raw[..., :M], dim=-1)
        means = 4.5 * torch.tanh(raw[..., M : 2 * M])
        sigmas = 0.08 + 2.5 * F.softplus(raw[..., 2 * M : 3 * M])
        return log_weights, means, sigmas

    def compute_log_z_and_weights(
        self,
        t_slice: torch.Tensor,
        phi: OperatorInputs,
        b_vec: BranchEncoding | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if b_vec is None:
            b_vec = self.encode_branch(phi)
        log_weights, means, sigmas = self._mixture_params(b_vec, t_slice)
        self._cached_bulk = (log_weights.detach(), means.detach(), sigmas.detach())
        log_z = torch.zeros_like(t_slice)
        return log_z, torch.exp(log_weights)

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
        log_weights, means, sigmas = self._mixture_params(b_vec, t)
        diff = (x - means) / sigmas
        comp_log = log_weights - 0.5 * math.log(2.0 * math.pi) - torch.log(sigmas) - 0.5 * (diff * diff)
        return torch.logsumexp(comp_log, dim=-1, keepdim=True)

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
        t_for_eval = t
        if x.ndim == 4 and t.ndim == 3:
            t_for_eval = t.unsqueeze(2).expand_as(x)
        elif x.ndim == 5 and t.ndim == 3:
            t_for_eval = t.unsqueeze(2).unsqueeze(3).expand_as(x)
        elif x.ndim == 5 and t.ndim == 4:
            t_for_eval = t.unsqueeze(3).expand_as(x)
        return self.raw_log_density(x, t_for_eval, phi, b_vec=b_vec)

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
        assert self._cached_bulk is not None, "Call compute_log_z_and_weights before sample_bulk_proposal."
        log_w, means, sigmas = self._cached_bulk  # (B, K, M_comp)
        B, K, M_comp = log_w.shape
        probs = torch.exp(log_w).clamp_min(1e-30)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        idx = torch.multinomial(probs.reshape(B * K, M_comp), n_samples, replacement=True).view(B, K, n_samples)
        m_draw = torch.gather(means, dim=-1, index=idx)
        s_draw = torch.gather(sigmas, dim=-1, index=idx)
        bulk_z = (m_draw + s_draw * torch.randn_like(m_draw)).unsqueeze(-1)

        def eval_log_pdf_fn(z: torch.Tensor) -> torch.Tensor:
            n_mid = z.ndim - 3
            view_shape = (B, K, *([1] * n_mid), M_comp)
            lw = log_w.view(view_shape)
            mn = means.view(view_shape)
            sg = sigmas.view(view_shape)
            df = (z - mn) / sg
            clog = lw - 0.5 * math.log(2.0 * math.pi) - torch.log(sg) - 0.5 * (df * df)
            return torch.logsumexp(clog, dim=-1, keepdim=True)

        log_bulk_pdf = eval_log_pdf_fn(bulk_z)
        return bulk_z, log_bulk_pdf, eval_log_pdf_fn


class GaussianBaseFlowOperator(nn.Module):
    """Transition-CNF-style bi-Lipschitz Normalizing Flow pushing forward N(0, 1).

    Forward pushforward:
      x = T(xi; Phi, t) = mu + sigma0 * [xi + sum_j w_j * tanh(c_j * (xi - delta_j))]
    Strictly invertible (T'(xi) >= sigma0 > 0) with global quadratic Newton + 2 unrolled
    autograd steps so 1st & 2nd derivatives w.r.t. (x, t, theta) are exact.
    """

    def __init__(
        self,
        num_sensors: int = 64,
        num_params: int = 5,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim: int = 48,
        n_radial: int = 8,
        activation: str = "silu",
        t_max: float = 2.0,
        param_center: tuple[float, ...] = (0.0, 1.0, 0.3, 1.65, 0.25),
        param_scale: tuple[float, ...] = (1.0, 1.0, 0.25, 0.35, 0.25),
    ) -> None:
        super().__init__()
        branch_hidden_dims = branch_hidden_dims or [80, 80]
        trunk_hidden_dims = trunk_hidden_dims or [80, 80]
        self.num_params = int(num_params)
        self.latent_dim = int(latent_dim)
        self.n_radial = int(n_radial)
        self.t_max = float(t_max)

        out_dim = 2 + 3 * self.n_radial
        self.branch = BranchNet(
            num_sensors=num_sensors,
            num_params=num_params,
            hidden_dims=branch_hidden_dims,
            latent_dim=latent_dim,
            activation=activation,
            param_center=param_center,
            param_scale=param_scale,
        )
        self.ic_head = _make_mlp(latent_dim, trunk_hidden_dims, out_dim, activation=activation)
        self.pde_head = _make_mlp(latent_dim + num_params + 1, trunk_hidden_dims, out_dim, activation=activation)
        self._cached_flow: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def encode_branch(self, phi: OperatorInputs) -> BranchEncoding:
        return self.branch(phi)

    def _flow_params(
        self,
        b_vec: BranchEncoding,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = b_vec.b_p0.shape[0]
        n_mid = t.ndim - 2
        t_pos = t.clamp_min(0.0)
        t_norm = 2.0 * (t / self.t_max) - 1.0
        b_p0_exp = b_vec.b_p0.view(B, *([1] * n_mid), self.latent_dim).expand(*t.shape[:-1], self.latent_dim)

        ic_raw = self.ic_head(b_p0_exp)
        b_eff, p_norm_g = self.branch.combine_at_time(b_vec, t)
        b_eff_exp = b_eff.expand(*t.shape[:-1], self.latent_dim)
        p_norm_exp = p_norm_g.expand(*t.shape[:-1], self.num_params)
        pde_raw = self.pde_head(torch.cat([b_eff_exp, p_norm_exp, t_norm], dim=-1))

        w_t = t_pos / (0.25 + t_pos)
        raw = (1.0 - w_t) * ic_raw + w_t * pde_raw
        K = self.n_radial
        mu = 3.0 * torch.tanh(raw[..., 0:1])
        sigma0 = 0.15 + 1.5 * F.softplus(raw[..., 1:2])
        w = 0.45 * F.softplus(raw[..., 2 : 2 + K]) / float(K)
        c = 0.4 + 1.4 * torch.sigmoid(raw[..., 2 + K : 2 + 2 * K])
        delta = 3.0 * torch.tanh(raw[..., 2 + 2 * K : 2 + 3 * K])
        return mu, sigma0, w, c, delta

    @staticmethod
    def _forward_transform_and_deriv(
        xi: torch.Tensor,
        mu: torch.Tensor,
        sigma0: torch.Tensor,
        w: torch.Tensor,
        c: torch.Tensor,
        delta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        arg = c * (xi - delta)
        th = torch.tanh(arg)
        sech2 = 1.0 - th * th
        x_val = mu + sigma0 * (xi + (w * th).sum(dim=-1, keepdim=True))
        dxdxi = sigma0 * (1.0 + (w * c * sech2).sum(dim=-1, keepdim=True))
        return x_val, dxdxi

    @classmethod
    def _invert(
        cls,
        x: torch.Tensor,
        mu: torch.Tensor,
        sigma0: torch.Tensor,
        w: torch.Tensor,
        c: torch.Tensor,
        delta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Phase 1: Exact root bracket since |tanh(.)| < 1 => |(T(xi)-mu)/sigma0 - xi| <= sum(w_j).
        # Initial bisection shrinks bracket by 2^10 = 1024x, then safeguarded rtsafe Newton-bisection
        # (with periodic bisection anti-cycling) converges to machine precision even on steep cliffs.
        with torch.no_grad():
            mu_d, s_d = mu.detach(), sigma0.detach()
            w_d, c_d, d_d = w.detach(), c.detach(), delta.detach()
            x_d = x.detach()
            w_sum = w_d.sum(dim=-1, keepdim=True)
            x_std = (x_d - mu_d) / s_d
            lo = x_std - w_sum - 0.1
            hi = x_std + w_sum + 0.1
            xi = 0.5 * (lo + hi)
            for _ in range(8):
                arg = c_d * (xi - d_d)
                fx = mu_d + s_d * (xi + (w_d * torch.tanh(arg)).sum(dim=-1, keepdim=True))
                lo = torch.where(fx < x_d, xi, lo)
                hi = torch.where(fx >= x_d, xi, hi)
                xi = 0.5 * (lo + hi)
            for it in range(10):
                fx, fp = cls._forward_transform_and_deriv(xi, mu_d, s_d, w_d, c_d, d_d)
                lo = torch.where(fx < x_d, xi, lo)
                hi = torch.where(fx >= x_d, xi, hi)
                if it % 3 == 2:
                    xi = 0.5 * (lo + hi)
                else:
                    xi_new = xi - (fx - x_d) / fp.clamp_min(1e-6)
                    out = (xi_new <= lo) | (xi_new >= hi)
                    xi = torch.where(out, 0.5 * (lo + hi), xi_new)

        # Phase 2: 3 unrolled differentiable Newton steps preserve exact 1st & 2nd derivatives
        for _ in range(3):
            fx, fp = cls._forward_transform_and_deriv(xi, mu, sigma0, w, c, delta)
            xi = xi - (fx - x) / fp.clamp_min(1e-6)

        _, dxdxi = cls._forward_transform_and_deriv(xi, mu, sigma0, w, c, delta)
        return xi, dxdxi

    def compute_log_z_and_weights(
        self,
        t_slice: torch.Tensor,
        phi: OperatorInputs,
        b_vec: BranchEncoding | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if b_vec is None:
            b_vec = self.encode_branch(phi)
        mu, sigma0, w, c, delta = self._flow_params(b_vec, t_slice)
        self._cached_flow = (mu.detach(), sigma0.detach(), w.detach(), c.detach(), delta.detach())
        log_z = torch.zeros_like(t_slice)
        dummy_w = torch.ones_like(t_slice)
        self._cached_t = t_slice.detach()
        return log_z, dummy_w

    def _log_base_density(self, xi: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return -0.5 * math.log(2.0 * math.pi) - 0.5 * (xi * xi)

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
        mu, sigma0, w, c, delta = self._flow_params(b_vec, t)
        xi, dxdxi = self._invert(x, mu, sigma0, w, c, delta)
        return self._log_base_density(xi, t) - torch.log(dxdxi.clamp_min(1e-12))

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
        t_for_eval = t
        if x.ndim == 4 and t.ndim == 3:
            t_for_eval = t.unsqueeze(2).expand_as(x)
        elif x.ndim == 5 and t.ndim == 3:
            t_for_eval = t.unsqueeze(2).unsqueeze(3).expand_as(x)
        elif x.ndim == 5 and t.ndim == 4:
            t_for_eval = t.unsqueeze(3).expand_as(x)
        return self.raw_log_density(x, t_for_eval, phi, b_vec=b_vec)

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
        assert self._cached_flow is not None, "Call compute_log_z_and_weights before sample_bulk_proposal."
        mu_f, s_f, w_f, c_f, d_f = self._cached_flow  # shapes (B, K, 1) and (B, K, K_rad)
        B, K, _ = mu_f.shape
        xi = torch.randn(B, K, n_samples, 1, device=mu_f.device, dtype=mu_f.dtype)
        bulk_z, dxdxi_b = self._forward_transform_and_deriv(
            xi,
            mu_f.unsqueeze(2),
            s_f.unsqueeze(2),
            w_f.unsqueeze(2),
            c_f.unsqueeze(2),
            d_f.unsqueeze(2),
        )
        log_bulk_pdf = -0.5 * math.log(2.0 * math.pi) - 0.5 * (xi * xi) - torch.log(dxdxi_b.clamp_min(1e-12))

        def eval_log_pdf_fn(z: torch.Tensor) -> torch.Tensor:
            n_mid = z.ndim - 3
            mu_e = mu_f.view(B, K, *([1] * n_mid), 1)
            s_e = s_f.view(B, K, *([1] * n_mid), 1)
            w_e = w_f.view(B, K, *([1] * n_mid), self.n_radial)
            c_e = c_f.view(B, K, *([1] * n_mid), self.n_radial)
            d_e = d_f.view(B, K, *([1] * n_mid), self.n_radial)
            xi_z, dxdxi_z = self._invert(z, mu_e, s_e, w_e, c_e, d_e)
            return -0.5 * math.log(2.0 * math.pi) - 0.5 * (xi_z * xi_z) - torch.log(dxdxi_z.clamp_min(1e-12))

        return bulk_z, log_bulk_pdf, eval_log_pdf_fn


class SingleInstanceLogPINN(nn.Module):
    """Single-instance symmetric Levy Log-PIDE solver (Score-fPINN comparison baseline).

    Solves ONE fixed (p0, theta, alpha, lambda_jump) instance without operator generalization,
    requiring full retraining for each new parameter query.
    """

    def __init__(
        self,
        hidden_dims: list[int] | None = None,
        fourier_features: int = 16,
        activation: str = "silu",
        ell: float = 2.0,
        drift_degree_gamma: int = 3,
        t_max: float = 2.0,
        n_quadrature: int = 128,
        ic_s0: float = 0.6,
    ) -> None:
        super().__init__()
        hidden_dims = hidden_dims or [80, 80, 80]
        self.ell = float(ell)
        self.drift_degree_gamma = int(drift_degree_gamma)
        self.t_max = float(t_max)
        self.ic_s0 = float(ic_s0)
        self.trunk = TrunkNet(
            coord_dim=1,
            hidden_dims=hidden_dims,
            latent_dim=1,
            fourier_features=fourier_features,
            t_max=t_max,
            activation=activation,
            fourier_scale=0.50,
        )
        self.tail_head = _make_mlp(1, [32], 4, activation=activation)
        nodes, weights, c_left, c_right = gauss_legendre_1d(n_quadrature)
        self.register_buffer("gl_nodes", nodes, persistent=False)
        self.register_buffer("gl_weights", weights, persistent=False)
        self.register_buffer("gl_cell_left", c_left, persistent=False)
        self.register_buffer("gl_cell_right", c_right, persistent=False)

    def encode_branch(self, phi: OperatorInputs) -> torch.Tensor:
        return phi.params

    def _envelope_params(
        self,
        t: torch.Tensor,
        phi: OperatorInputs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = phi.params.shape[0]
        t_norm = 2.0 * (t / self.t_max) - 1.0
        raw = self.tail_head(t_norm)
        t_pos = t.clamp_min(0.0)
        alpha = phi.alpha.view(B, *([1] * (t.ndim - 1)))
        lam = phi.lambda_jump.view(B, *([1] * (t.ndim - 1)))
        D_val = phi.D.view(B, *([1] * (t.ndim - 1))).clamp_min(0.05)
        a_val = phi.a.view(B, *([1] * (t.ndim - 1)))
        b_conf = phi.b.view(B, *([1] * (t.ndim - 1))).clamp_min(0.25)

        kappa = (alpha + float(self.drift_degree_gamma - 1)).clamp_min(1.05)
        D_core = (D_val + 0.85 * lam.clamp_min(0.0)).clamp_min(0.10)
        beta_ic = 0.5 * (self.ell / self.ic_s0) ** 2
        w2 = 1.0 - torch.exp(-1.5 * t_pos)
        w4 = 1.0 - torch.exp(-(3.5 * b_conf + 1.0) * t_pos)
        c2_eq = (a_val * (self.ell ** 2) / D_core).clamp(-25.0, 25.0)
        c2_quad = (1.0 - w2) * (-beta_ic) + w2 * (c2_eq + 1.2 * torch.tanh(raw[..., 0:1]))
        beta4_eq = 2.0 * b_conf * (self.ell ** 4) / D_core
        beta_conf = w4 * beta4_eq * torch.exp(0.25 * torch.tanh(raw[..., 1:2]))

        c1_alpha = levy_stable_c1(alpha).clamp_min(0.0)
        alpha_gate = torch.tanh((2.0 - alpha).clamp_min(0.0) / 0.01).pow(6)
        gamma_tail = (1.0 / (alpha * b_conf)) * torch.exp(0.35 * torch.tanh(raw[..., 2:3]))
        time_factor = 0.85 * (t_pos / (0.03 + t_pos))
        ell_scale = torch.exp(-(1.0 + kappa) * math.log(self.ell))
        pi_tail = ell_scale * lam.clamp_min(0.0) * c1_alpha * alpha_gate * time_factor * gamma_tail
        return kappa, beta_conf, pi_tail, c2_quad, torch.zeros_like(t)

    def _s_no(self, u: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        u_sq = (u * u).sum(dim=-1, keepdim=True)
        raw = self.trunk(u, t) - self.trunk(torch.zeros_like(u), t)
        s_bounded = 8.0 * torch.tanh(raw / 8.0)
        return ((1.0 - u_sq).clamp_min(0.0) ** 3) * s_bounded

    def raw_log_density(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        phi: OperatorInputs,
        b_vec: torch.Tensor | None = None,
        env_params: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        if env_params is None:
            kappa, beta_conf, pi_tail, c2_quad, c1_lin = self._envelope_params(t, phi)
        else:
            kappa, beta_conf, pi_tail, c2_quad, c1_lin = env_params
        u = forward_u(x, mu=0.0, ell=self.ell)
        env = log_tail_envelope(
            x,
            kappa=kappa,
            beta_conf=beta_conf,
            pi_tail=pi_tail,
            mu=0.0,
            ell=self.ell,
            drift_degree_gamma=self.drift_degree_gamma,
            c2_quad=c2_quad,
            c1_lin=c1_lin,
        )
        return self._s_no(u, t) + env

    def compute_log_z_and_weights(
        self,
        t_slice: torch.Tensor,
        phi: OperatorInputs,
        b_vec: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, K, _ = t_slice.shape
        Q = self.gl_nodes.shape[0]
        dtype = t_slice.dtype
        u_q = self.gl_nodes.to(dtype=dtype).view(1, 1, Q, 1).expand(B, K, Q, 1)
        t_q = t_slice.unsqueeze(2).expand(B, K, Q, 1)
        w_q = self.gl_weights.to(dtype=dtype).view(1, 1, Q, 1)
        s_no_q = self._s_no(u_q, t_q)
        kappa, beta_conf, pi_tail, c2_quad, c1_lin = self._envelope_params(t_slice.unsqueeze(2), phi)
        env_jac_q = log_pullback_envelope_and_jacobian(
            u_q,
            kappa=kappa,
            beta_conf=beta_conf,
            pi_tail=pi_tail,
            ell=self.ell,
            drift_degree_gamma=self.drift_degree_gamma,
            c2_quad=c2_quad,
            c1_lin=c1_lin,
        )
        log_weighted_q = s_no_q + env_jac_q + torch.log(w_q)
        m_z = log_weighted_q.amax(dim=2, keepdim=True).detach()
        log_z = m_z.squeeze(2) + torch.log(torch.exp((log_weighted_q - m_z).clamp_min(-80.0)).sum(dim=2).clamp_min(1e-38))
        cell_probs = torch.softmax((log_weighted_q - m_z).squeeze(-1), dim=-1)
        return log_z, cell_probs

    def log_prob(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        phi: OperatorInputs,
        b_vec: torch.Tensor | None = None,
        log_z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t_slice = _resolve_t_slice(t)
        if log_z is None:
            log_z, _ = self.compute_log_z_and_weights(t_slice, phi)
        t_for_eval = t
        env_exp: tuple[torch.Tensor, ...] | None = None
        if x.ndim == 4 and t.ndim == 3:
            t_for_eval = t.unsqueeze(2).expand_as(x)
            kp, bt, pt, c2, c1 = self._envelope_params(t_slice, phi)
            env_exp = tuple(p.unsqueeze(2) for p in (kp, bt, pt, c2, c1))
        elif x.ndim == 5 and t.ndim == 3:
            t_for_eval = t.unsqueeze(2).unsqueeze(3).expand_as(x)
            kp, bt, pt, c2, c1 = self._envelope_params(t_slice, phi)
            env_exp = tuple(p.unsqueeze(2).unsqueeze(3) for p in (kp, bt, pt, c2, c1))
        elif x.ndim == 5 and t.ndim == 4:
            t_for_eval = t.unsqueeze(3).expand_as(x)
        s_raw = self.raw_log_density(x, t_for_eval, phi, env_params=env_exp)
        log_z_exp = log_z.view(log_z.shape[:-1] + (1,) * (s_raw.ndim - log_z.ndim) + (1,)) if log_z.ndim < s_raw.ndim else log_z
        return s_raw - log_z_exp

    def prob(self, x: torch.Tensor, t: torch.Tensor, phi: OperatorInputs) -> torch.Tensor:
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
        u_draw = (c_left[q_idx] + torch.rand_like(c_left[q_idx]) * (c_right[q_idx] - c_left[q_idx])).clamp(-1.0 + 1e-6, 1.0 - 1e-6).unsqueeze(-1)
        bulk_z = inverse_x(u_draw, mu=0.0, ell=self.ell)

        def eval_log_pdf_fn(z: torch.Tensor) -> torch.Tensor:
            u_z = forward_u(z, mu=0.0, ell=self.ell).squeeze(-1)
            flat_u = u_z.reshape(B, K, -1).contiguous()
            idx = torch.searchsorted(c_right[:-1], flat_u, right=False).clamp(0, Q - 1)
            p_q = torch.gather(probs_det, dim=-1, index=idx)
            w_q = w_gl[idx]
            log_pu = (torch.log(p_q.clamp_min(1e-30)) - torch.log(w_q)).view(u_z.shape).unsqueeze(-1)
            return log_pu + log_abs_det_jacobian_u_wrt_x(z, mu=0.0, ell=self.ell)

        return bulk_z, eval_log_pdf_fn(bulk_z), eval_log_pdf_fn


class ScorePINNOperator(nn.Module):
    """Parametric Score-based DeepONet (operator extension of Score-fPINN, Hu et al. 2024).

    Models the score field s_theta(x, t; Phi) = grad_x log p with an integrable confining score
    drift -beta_conf * x^3 and recovers log p_tilde(x, t; Phi) = int_0^x s_theta(xi, t; Phi) dxi
    by exact differentiable Gauss-Legendre path quadrature, normalized on R via float64 composite GL.
    """

    def __init__(
        self,
        num_sensors: int = 64,
        num_params: int = 5,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim: int = 48,
        fourier_features: int = 16,
        activation: str = "silu",
        ell: float = 2.0,
        t_max: float = 2.0,
        n_quadrature: int = 128,
        param_center: tuple[float, ...] = (0.0, 1.0, 0.3, 1.65, 0.25),
        param_scale: tuple[float, ...] = (1.0, 1.0, 0.25, 0.35, 0.25),
    ) -> None:
        super().__init__()
        branch_hidden_dims = branch_hidden_dims or [80, 80]
        trunk_hidden_dims = trunk_hidden_dims or [80, 80]
        self.latent_dim = int(latent_dim)
        self.ell = float(ell)
        self.t_max = float(t_max)

        self.branch = BranchNet(
            num_sensors=num_sensors,
            num_params=num_params,
            hidden_dims=branch_hidden_dims,
            latent_dim=latent_dim,
            activation=activation,
            param_center=param_center,
            param_scale=param_scale,
        )
        self.trunk = TrunkNet(
            coord_dim=1,
            hidden_dims=trunk_hidden_dims,
            latent_dim=latent_dim,
            fourier_features=fourier_features,
            t_max=t_max,
            activation=activation,
            fourier_scale=0.35,
        )
        self.score_head = _make_mlp(latent_dim + 1, [latent_dim], 1, activation=activation)
        self.conf_head = _make_mlp(latent_dim + num_params + 1, [32], 2, activation=activation)

        nodes, weights, c_left, c_right = composite_gauss_legendre_1d(
            n_per_panel=28 if int(n_quadrature) >= 128 else 16,
            dtype=torch.float64,
        )
        self.register_buffer("gl_nodes", nodes, persistent=False)
        self.register_buffer("gl_weights", weights, persistent=False)
        self.register_buffer("gl_cell_left", c_left, persistent=False)
        self.register_buffer("gl_cell_right", c_right, persistent=False)

        # 6-node GL quadrature on [0, 1] for differentiable path integration of residual score
        p_n, p_w, _, _ = gauss_legendre_1d(6)
        self.register_buffer("path_s", 0.5 * (p_n + 1.0), persistent=False)
        self.register_buffer("path_w", 0.5 * p_w, persistent=False)

    def encode_branch(self, phi: OperatorInputs) -> BranchEncoding:
        return self.branch(phi)

    def _confining_coeff(self, b_vec: BranchEncoding, t: torch.Tensor, phi: OperatorInputs) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        B = b_vec.b_p0.shape[0]
        t_pos = t.clamp_min(0.0)
        t_norm = 2.0 * (t_pos / self.t_max) - 1.0
        b_eff, p_norm_g = self.branch.combine_at_time(b_vec, t_pos)
        tp = t.shape[:-1]
        raw = self.conf_head(torch.cat([b_eff.expand(*tp, self.latent_dim), p_norm_g.expand(*tp, p_norm_g.shape[-1]), t_norm], dim=-1))
        b_phys = phi.b.view(B, *([1] * (t.ndim - 1))).clamp_min(0.25)
        D_eff = (phi.D + 0.5 * phi.lambda_jump).view(B, *([1] * (t.ndim - 1))).clamp_min(0.1)
        s0_hat = b_vec.s0_hat.view(B, *([1] * (t.ndim - 1))).clamp_min(0.1)
        m0_hat = b_vec.m0_hat.view(B, *([1] * (t.ndim - 1)))
        beta2 = ((0.5 + b_phys) / D_eff).clamp(0.35, 2.5) * torch.exp(0.30 * torch.tanh(raw[..., 0:1]))
        ic_w = torch.exp(-5.0 * t_pos)
        mu0 = m0_hat + (1.0 - ic_w) * 0.2 * torch.tanh(raw[..., 1:2])
        return beta2 * (1.0 - ic_w), (ic_w, mu0, s0_hat)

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
        dtype = x.dtype
        beta2_w, (ic_w, mu0, s0_hat) = self._confining_coeff(b_vec, t, phi)
        # Exact path integral int_0^x [ic_w * (-(xi-mu0)/s0^2) - beta2_w * (xi - mu0)] dxi
        s_ic_int = ic_w * (-0.5 * ((x - mu0) ** 2 - mu0 * mu0) / (s0_hat * s0_hat))
        s_conf_int = -0.5 * beta2_w * ((x - mu0) ** 2 - mu0 * mu0)

        ps = self.path_s.to(dtype=dtype)
        pw = self.path_w.to(dtype=dtype)
        P = ps.shape[0]
        x_mid = x.unsqueeze(-2) * ps.view(*([1] * (x.ndim - 1)), P, 1)
        t_mid = t.unsqueeze(-2).expand_as(x_mid)
        u_mid = forward_u(x_mid, mu=0.0, ell=self.ell)
        tau = self.trunk(u_mid, t_mid)
        b_eff, _ = self.branch.combine_at_time(b_vec, t)
        dot = (b_eff.unsqueeze(-2) * tau).sum(dim=-1, keepdim=True) / math.sqrt(self.latent_dim)
        raw_net = 8.0 * torch.tanh(dot / 8.0) / (1.0 + 0.08 * (x_mid * x_mid))
        res_int = (1.0 - ic_w) * (x.unsqueeze(-2) * (raw_net * pw.view(*([1] * (x.ndim - 1)), P, 1))).sum(dim=-2)
        return (s_ic_int + s_conf_int + res_int).clamp(-450.0, 120.0)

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
        u_q = self.gl_nodes.to(dtype=dtype).view(1, 1, Q, 1).expand(B, K, Q, 1)
        t_q = t_slice.unsqueeze(2).expand(B, K, Q, 1)
        u_q64 = self.gl_nodes.view(1, 1, Q, 1).expand(B, K, Q, 1)
        w_q64 = self.gl_weights.view(1, 1, Q, 1)
        x_q = inverse_x(u_q, mu=0.0, ell=self.ell)
        s_raw_q = self.raw_log_density(x_q, t_q, phi, b_vec=b_vec)
        s_q64 = u_q64 * u_q64
        oms_q64 = (1.0 - s_q64).clamp_min(1e-12)
        log_jac_q64 = math.log(self.ell) + torch.log1p(s_q64) - 2.0 * torch.log(oms_q64)
        lw64 = s_raw_q.to(torch.float64) + log_jac_q64 + torch.log(w_q64)
        m_z64 = lw64.amax(dim=2, keepdim=True).detach()
        log_z64 = m_z64.squeeze(2) + torch.log(torch.exp((lw64 - m_z64).clamp_min(-120.0)).sum(dim=2).clamp_min(1e-300))
        log_z = log_z64.to(dtype=dtype)
        cell_probs = torch.softmax((lw64 - m_z64).squeeze(-1), dim=-1).to(dtype=dtype)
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
        t_slice = _resolve_t_slice(t)
        if log_z is None:
            log_z, _ = self.compute_log_z_and_weights(t_slice, phi, b_vec=b_vec)
        t_for_eval = t
        if x.ndim == 4 and t.ndim == 3:
            t_for_eval = t.unsqueeze(2).expand_as(x)
        elif x.ndim == 5 and t.ndim == 3:
            t_for_eval = t.unsqueeze(2).unsqueeze(3).expand_as(x)
        elif x.ndim == 5 and t.ndim == 4:
            t_for_eval = t.unsqueeze(3).expand_as(x)
        s_raw = self.raw_log_density(x, t_for_eval, phi, b_vec=b_vec)
        lz_exp = log_z.view(log_z.shape[:-1] + (1,) * (s_raw.ndim - log_z.ndim) + (1,)) if log_z.ndim < s_raw.ndim else log_z
        return s_raw - lz_exp

    def prob(self, x: torch.Tensor, t: torch.Tensor, phi: OperatorInputs) -> torch.Tensor:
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
        u_draw = (c_left[q_idx] + torch.rand_like(c_left[q_idx]) * (c_right[q_idx] - c_left[q_idx])).clamp(-1.0 + 1e-6, 1.0 - 1e-6).unsqueeze(-1)
        bulk_z = inverse_x(u_draw, mu=0.0, ell=self.ell)

        def eval_log_pdf_fn(z: torch.Tensor) -> torch.Tensor:
            u_z = forward_u(z, mu=0.0, ell=self.ell).squeeze(-1)
            flat_u = u_z.reshape(B, K, -1).contiguous()
            idx = torch.searchsorted(c_right[:-1], flat_u, right=False).clamp(0, Q - 1)
            p_q = torch.gather(probs_det, dim=-1, index=idx)
            w_q = w_gl[idx]
            log_pu = (torch.log(p_q.clamp_min(1e-30)) - torch.log(w_q)).view(u_z.shape).unsqueeze(-1)
            return log_pu + log_abs_det_jacobian_u_wrt_x(z, mu=0.0, ell=self.ell)

        return bulk_z, eval_log_pdf_fn(bulk_z), eval_log_pdf_fn


class LevyScorePINNOperator(ScorePINNOperator):
    """Heavy-tail Levy Score Operator (parametric extension of Score-fPINN & Levy Score Flow).

    Replaces ScorePINNOperator's Gaussian-only quadratic reference score with an integrable
    branch-adaptive Student-t / Lorentzian score -(nu + 1)(x - mu0) / (nu * sigma_t^2 + (x - mu0)^2),
    yielding algebraic power-law tails with learnable exponent nu(Phi, t) in (1.08, 26.08) and exact
    whole-space normalization over float64 composite GL quadrature.
    """

    def __init__(
        self,
        num_sensors: int = 64,
        num_params: int = 5,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim: int = 48,
        fourier_features: int = 16,
        activation: str = "silu",
        ell: float = 2.0,
        t_max: float = 2.0,
        n_quadrature: int = 128,
        param_center: tuple[float, ...] = (0.0, 1.0, 0.3, 1.65, 0.25),
        param_scale: tuple[float, ...] = (1.0, 1.0, 0.25, 0.35, 0.25),
    ) -> None:
        super().__init__(
            num_sensors=num_sensors,
            num_params=num_params,
            branch_hidden_dims=branch_hidden_dims,
            trunk_hidden_dims=trunk_hidden_dims,
            latent_dim=latent_dim,
            fourier_features=fourier_features,
            activation=activation,
            ell=ell,
            t_max=t_max,
            n_quadrature=n_quadrature,
            param_center=param_center,
            param_scale=param_scale,
        )
        self.num_params = int(num_params)
        self.conf_head = _make_mlp(latent_dim + num_params + 1, [32], 3, activation=activation)
        with torch.no_grad():
            nn.init.normal_(self.conf_head[-1].weight, mean=0.0, std=0.02)
            self.conf_head[-1].bias.zero_()
            self.conf_head[-1].bias[2] = -2.0

    def _lorentz_ref_params(
        self,
        b_vec: BranchEncoding,
        t: torch.Tensor,
        phi: OperatorInputs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = b_vec.b_p0.shape[0]
        t_pos = t.clamp_min(0.0)
        t_norm = 2.0 * (t_pos / self.t_max) - 1.0
        b_eff, p_norm_g = self.branch.combine_at_time(b_vec, t_pos)
        tp = t.shape[:-1]
        raw = self.conf_head(
            torch.cat([b_eff.expand(*tp, self.latent_dim), p_norm_g.expand(*tp, self.num_params), t_norm], dim=-1)
        )
        view_s = (B, *([1] * (t.ndim - 1)))
        if self.num_params == 5:
            conf_rate = (0.5 + phi.params[:, 1].view(*view_s).clamp_min(0.0) + 0.5 * (-phi.params[:, 0].view(*view_s)).clamp_min(0.0)).clamp_min(0.25)
            D_eff = (phi.params[:, 2].view(*view_s) + 0.5 * phi.params[:, 4].view(*view_s).clamp_min(0.0)).clamp_min(0.10)
        else:
            conf_rate = (0.5 + (-phi.params[:, 0].view(*view_s)).clamp_min(0.10)).clamp_min(0.25)
            D_eff = (phi.params[:, 1].view(*view_s) + 0.5 * phi.params[:, 2].view(*view_s).clamp_min(0.0)).clamp_min(0.10)
        s0_hat = b_vec.s0_hat.view(*view_s).clamp_min(0.10)
        m0_hat = b_vec.m0_hat.view(*view_s)
        sig_phys = torch.sqrt((D_eff / conf_rate).clamp(0.15, 2.50))
        sig_t = sig_phys * torch.exp(0.35 * torch.tanh(raw[..., 0:1]))
        ic_w = torch.exp(-5.0 * t_pos)
        mu0 = m0_hat + (1.0 - ic_w) * 0.25 * torch.tanh(raw[..., 1:2])
        nu = 1.30 + 20.0 * torch.sigmoid(raw[..., 2:3])
        return ic_w, sig_t, mu0, s0_hat, nu, t_pos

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
        dtype = x.dtype
        ic_w, sig_t, mu0, s0_hat, nu, _ = self._lorentz_ref_params(b_vec, t, phi)
        log_ic = -0.5 * math.log(2.0 * math.pi) - torch.log(s0_hat) - 0.5 * (((x - mu0) / s0_hat) ** 2)
        log_ct = (
            torch.lgamma(0.5 * (nu + 1.0))
            - torch.lgamma(0.5 * nu)
            - 0.5 * (math.log(math.pi) + torch.log(nu))
            - torch.log(sig_t.clamp_min(1e-4))
        )
        denom_t = (nu * (sig_t * sig_t)).clamp_min(1e-4)
        log_lor = log_ct - 0.5 * (nu + 1.0) * torch.log1p(((x - mu0) ** 2) / denom_t)
        one_minus_w = (1.0 - ic_w).clamp_min(1e-12)
        has_tail = (1.0 - ic_w) > 1e-12
        a_ref = torch.log(ic_w.clamp_min(1e-12)) + log_ic
        b_ref = torch.where(has_tail, torch.log(one_minus_w) + log_lor, a_ref - 80.0)
        s_ref = torch.where(has_tail, _safe_logaddexp_1d(a_ref, b_ref), log_ic)

        ps = self.path_s.to(dtype=dtype)
        pw = self.path_w.to(dtype=dtype)
        P = ps.shape[0]
        x_mid = x.unsqueeze(-2) * ps.view(*([1] * (x.ndim - 1)), P, 1)
        t_mid = t.unsqueeze(-2).expand_as(x_mid)
        u_mid = forward_u(x_mid, mu=0.0, ell=self.ell)
        tau = self.trunk(u_mid, t_mid)
        b_eff, _ = self.branch.combine_at_time(b_vec, t)
        dot = (b_eff.unsqueeze(-2) * tau).sum(dim=-1, keepdim=True) / math.sqrt(self.latent_dim)
        raw_net = 8.0 * torch.tanh(dot / 8.0) / (1.0 + 0.15 * (x_mid * x_mid))
        res_int = (1.0 - ic_w) * (x.unsqueeze(-2) * (raw_net * pw.view(*([1] * (x.ndim - 1)), P, 1))).sum(dim=-2)
        return (s_ref + res_int).clamp(-450.0, 120.0)


class CauchyBaseFlowOperator(GaussianBaseFlowOperator):
    """Fractional-KRnet-style Heavy-Tailed Normalizing Flow (Zeng, Wan & Zhou, 2023).

    Identical bi-Lipschitz flow architecture and safeguarded Newton inversion as
    GaussianBaseFlowOperator, but replaces the Gaussian base with a causal t=0->t>0
    Gaussian-to-Cauchy (t_1) mixture base fixing algebraic slope to -(1 + nu) = -2.0.
    """

    def _log_base_density(self, xi: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_pos = t.clamp_min(0.0)
        g_t = torch.tanh(3.0 * t_pos)
        log_gauss = -0.5 * math.log(2.0 * math.pi) - 0.5 * (xi * xi)
        log_cauchy = -math.log(math.pi) - torch.log1p(xi * xi)
        has_tail = g_t > 1e-18
        safe_g = torch.where(has_tail, g_t.clamp(1e-30, 1.0 - 1e-7), torch.full_like(g_t, 1e-30))
        a_term = torch.log1p(-safe_g) + log_gauss
        b_term = torch.where(has_tail, torch.log(safe_g) + log_cauchy, a_term - 80.0)
        return torch.where(has_tail, _safe_logaddexp_1d(a_term, b_term), log_gauss)

    @torch.no_grad()
    def sample_bulk_proposal(
        self,
        cell_probs: torch.Tensor,
        n_samples: int,
        mu: torch.Tensor | float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        assert self._cached_flow is not None, "Call compute_log_z_and_weights before sample_bulk_proposal."
        mu_f, s_f, w_f, c_f, d_f = self._cached_flow
        B, K, _ = mu_f.shape
        t_cached = getattr(self, "_cached_t", torch.ones_like(mu_f))
        g_t = torch.tanh(3.0 * t_cached.clamp_min(0.0))

        xi_g = torch.randn(B, K, n_samples, 1, device=mu_f.device, dtype=mu_f.dtype)
        u_c = torch.rand(B, K, n_samples, 1, device=mu_f.device, dtype=mu_f.dtype).clamp(2e-4, 1.0 - 2e-4)
        xi_c = torch.tan(math.pi * (u_c - 0.5)).clamp(-500.0, 500.0)
        is_c = torch.rand(B, K, n_samples, 1, device=mu_f.device, dtype=mu_f.dtype) < g_t.unsqueeze(2)
        xi = torch.where(is_c, xi_c, xi_g)

        bulk_z, dxdxi_b = self._forward_transform_and_deriv(
            xi,
            mu_f.unsqueeze(2),
            s_f.unsqueeze(2),
            w_f.unsqueeze(2),
            c_f.unsqueeze(2),
            d_f.unsqueeze(2),
        )
        log_bulk_pdf = self._log_base_density(xi, t_cached.unsqueeze(2)) - torch.log(dxdxi_b.clamp_min(1e-12))

        def eval_log_pdf_fn(z: torch.Tensor) -> torch.Tensor:
            n_mid = z.ndim - 3
            mu_e = mu_f.view(B, K, *([1] * n_mid), 1)
            s_e = s_f.view(B, K, *([1] * n_mid), 1)
            w_e = w_f.view(B, K, *([1] * n_mid), self.n_radial)
            c_e = c_f.view(B, K, *([1] * n_mid), self.n_radial)
            d_e = d_f.view(B, K, *([1] * n_mid), self.n_radial)
            t_e = t_cached.view(B, K, *([1] * n_mid), 1)
            xi_z, dxdxi_z = self._invert(z, mu_e, s_e, w_e, c_e, d_e)
            return self._log_base_density(xi_z, t_e) - torch.log(dxdxi_z.clamp_min(1e-12))

        return bulk_z, log_bulk_pdf, eval_log_pdf_fn


class SMMOperator(nn.Module):
    """Adaptive Student-t Mixture Density Operator (heavy-tailed extension of PAPS-GMD).

    Preserves exact positivity and whole-space unit mass (log_z == 0) via M_comp
    adaptive Student-t components (nu_m in (1.08, 26.08)) conditioned on (Phi, t).
    """

    def __init__(
        self,
        num_sensors: int = 64,
        num_params: int = 5,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim: int = 48,
        n_components: int = 12,
        activation: str = "silu",
        t_max: float = 2.0,
        param_center: tuple[float, ...] = (0.0, 1.0, 0.3, 1.65, 0.25),
        param_scale: tuple[float, ...] = (1.0, 1.0, 0.25, 0.35, 0.25),
    ) -> None:
        super().__init__()
        branch_hidden_dims = branch_hidden_dims or [80, 80]
        trunk_hidden_dims = trunk_hidden_dims or [80, 80]
        self.num_params = int(num_params)
        self.latent_dim = int(latent_dim)
        self.n_components = int(n_components)
        self.t_max = float(t_max)

        self.branch = BranchNet(
            num_sensors=num_sensors,
            num_params=num_params,
            hidden_dims=branch_hidden_dims,
            latent_dim=latent_dim,
            activation=activation,
            param_center=param_center,
            param_scale=param_scale,
        )
        self.ic_head = _make_mlp(latent_dim, trunk_hidden_dims, 4 * self.n_components, activation=activation)
        self.pde_head = _make_mlp(latent_dim + num_params + 1, trunk_hidden_dims, 4 * self.n_components, activation=activation)
        self._cached_bulk: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def encode_branch(self, phi: OperatorInputs) -> BranchEncoding:
        return self.branch(phi)

    def _mixture_params(
        self,
        b_vec: BranchEncoding,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = b_vec.b_p0.shape[0]
        n_mid = t.ndim - 2
        t_pos = t.clamp_min(0.0)
        t_norm = 2.0 * (t / self.t_max) - 1.0
        b_p0_exp = b_vec.b_p0.view(B, *([1] * n_mid), self.latent_dim).expand(*t.shape[:-1], self.latent_dim)

        ic_raw = self.ic_head(b_p0_exp)
        b_eff, p_norm_g = self.branch.combine_at_time(b_vec, t)
        b_eff_exp = b_eff.expand(*t.shape[:-1], self.latent_dim)
        p_norm_exp = p_norm_g.expand(*t.shape[:-1], self.num_params)
        pde_raw = self.pde_head(torch.cat([b_eff_exp, p_norm_exp, t_norm], dim=-1))

        w_t = t_pos / (0.25 + t_pos)
        raw = (1.0 - w_t) * ic_raw + w_t * pde_raw
        M = self.n_components
        log_weights = F.log_softmax(raw[..., :M], dim=-1)
        means = 4.5 * torch.tanh(raw[..., M : 2 * M])
        sigmas = 0.08 + 2.5 * F.softplus(raw[..., 2 * M : 3 * M])
        nus = 1.08 + 25.0 * torch.sigmoid(raw[..., 3 * M : 4 * M])
        return log_weights, means, sigmas, nus

    @staticmethod
    def _eval_log_mixture(
        x: torch.Tensor,
        log_w: torch.Tensor,
        means: torch.Tensor,
        sigmas: torch.Tensor,
        nus: torch.Tensor,
    ) -> torch.Tensor:
        z = (x - means) / sigmas
        log_c = (
            torch.lgamma(0.5 * (nus + 1.0))
            - torch.lgamma(0.5 * nus)
            - 0.5 * (math.log(math.pi) + torch.log(nus))
            - torch.log(sigmas)
        )
        comp_log = log_w + log_c - 0.5 * (nus + 1.0) * torch.log1p((z * z) / nus)
        m = comp_log.amax(dim=-1, keepdim=True).detach()
        return m + torch.log(torch.exp((comp_log - m).clamp_min(-80.0)).sum(dim=-1, keepdim=True).clamp_min(1e-38))

    def compute_log_z_and_weights(
        self,
        t_slice: torch.Tensor,
        phi: OperatorInputs,
        b_vec: BranchEncoding | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if b_vec is None:
            b_vec = self.encode_branch(phi)
        log_weights, means, sigmas, nus = self._mixture_params(b_vec, t_slice)
        self._cached_bulk = (log_weights.detach(), means.detach(), sigmas.detach(), nus.detach())
        return torch.zeros_like(t_slice), torch.exp(log_weights)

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
        log_weights, means, sigmas, nus = self._mixture_params(b_vec, t)
        return self._eval_log_mixture(x, log_weights, means, sigmas, nus)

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
        t_for_eval = t
        if x.ndim == 4 and t.ndim == 3:
            t_for_eval = t.unsqueeze(2).expand_as(x)
        elif x.ndim == 5 and t.ndim == 3:
            t_for_eval = t.unsqueeze(2).unsqueeze(3).expand_as(x)
        elif x.ndim == 5 and t.ndim == 4:
            t_for_eval = t.unsqueeze(3).expand_as(x)
        return self.raw_log_density(x, t_for_eval, phi, b_vec=b_vec)

    def prob(self, x: torch.Tensor, t: torch.Tensor, phi: OperatorInputs) -> torch.Tensor:
        return torch.exp(self.log_prob(x, t, phi))

    @torch.no_grad()
    def sample_bulk_proposal(
        self,
        cell_probs: torch.Tensor,
        n_samples: int,
        mu: torch.Tensor | float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        assert self._cached_bulk is not None, "Call compute_log_z_and_weights before sample_bulk_proposal."
        log_w, means, sigmas, nus = self._cached_bulk
        B, K, M_comp = log_w.shape
        probs = torch.exp(log_w).clamp_min(1e-30)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        idx = torch.multinomial(probs.reshape(B * K, M_comp), n_samples, replacement=True).view(B, K, n_samples)
        m_draw = torch.gather(means, dim=-1, index=idx)
        s_draw = torch.gather(sigmas, dim=-1, index=idx)
        nu_draw = torch.gather(nus, dim=-1, index=idx)

        g = torch.randn_like(m_draw)
        half_nu = 0.5 * nu_draw
        chi2 = torch.distributions.Gamma(half_nu, torch.full_like(half_nu, 0.5)).sample()
        t_draw = g * torch.rsqrt((chi2 / nu_draw).clamp_min(1e-12))
        bulk_z = (m_draw + s_draw * t_draw).unsqueeze(-1)

        def eval_log_pdf_fn(z: torch.Tensor) -> torch.Tensor:
            n_mid = z.ndim - 3
            view_shape = (B, K, *([1] * n_mid), M_comp)
            return self._eval_log_mixture(
                z,
                log_w.view(view_shape),
                means.view(view_shape),
                sigmas.view(view_shape),
                nus.view(view_shape),
            )

        return bulk_z, eval_log_pdf_fn(bulk_z), eval_log_pdf_fn


class AdaptiveStudentTFlowOperator(GaussianBaseFlowOperator):
    """Learnable-tail Conditional Normalizing Flow (Adaptive-t-Flow).

    Extends Fractional-KRnet / Transition-CNF with a continuous branch-learned
    Student-t degree of freedom nu_theta(Phi, t) in (1.08, 26.08) and learned
    Gaussian-to-t mixing weight g_mix(Phi, t) while keeping exact unit whole-space mass.
    """

    def __init__(self, *args, activation: str = "silu", **kwargs) -> None:
        super().__init__(*args, activation=activation, **kwargs)
        self.aux_head = _make_mlp(self.latent_dim + self.num_params + 1, [32], 2, activation=activation)
        self._cached_tail: tuple[torch.Tensor, torch.Tensor] | None = None

    def _tail_params(
        self,
        b_vec: BranchEncoding,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = b_vec.b_p0.shape[0]
        t_pos = t.clamp_min(0.0)
        t_norm = 2.0 * (t / self.t_max) - 1.0
        b_eff, p_norm_g = self.branch.combine_at_time(b_vec, t)
        tp = t.shape[:-1]
        raw_aux = self.aux_head(
            torch.cat([b_eff.expand(*tp, self.latent_dim), p_norm_g.expand(*tp, self.num_params), t_norm], dim=-1)
        )
        nu = 1.08 + 25.0 * torch.sigmoid(raw_aux[..., 0:1])
        g_mix = 0.92 * torch.tanh(3.0 * t_pos) * torch.sigmoid(raw_aux[..., 1:2])
        return nu, g_mix

    @staticmethod
    def _log_base_mix_1d(xi: torch.Tensor, nu: torch.Tensor, g_mix: torch.Tensor) -> torch.Tensor:
        log_gauss = -0.5 * math.log(2.0 * math.pi) - 0.5 * (xi * xi)
        log_c = (
            torch.lgamma(0.5 * (nu + 1.0))
            - torch.lgamma(0.5 * nu)
            - 0.5 * (math.log(math.pi) + torch.log(nu))
        )
        log_studt = log_c - 0.5 * (nu + 1.0) * torch.log1p((xi * xi) / nu)
        has_tail = g_mix > 1e-18
        safe_g = torch.where(has_tail, g_mix.clamp(1e-30, 1.0 - 1e-7), torch.full_like(g_mix, 1e-30))
        a_term = torch.log1p(-safe_g) + log_gauss
        b_term = torch.where(has_tail, torch.log(safe_g) + log_studt, a_term - 80.0)
        return torch.where(has_tail, _safe_logaddexp_1d(a_term, b_term), log_gauss)

    def compute_log_z_and_weights(
        self,
        t_slice: torch.Tensor,
        phi: OperatorInputs,
        b_vec: BranchEncoding | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if b_vec is None:
            b_vec = self.encode_branch(phi)
        log_z, dummy_w = super().compute_log_z_and_weights(t_slice, phi, b_vec=b_vec)
        nu, g_mix = self._tail_params(b_vec, t_slice)
        self._cached_tail = (nu.detach(), g_mix.detach())
        return log_z, dummy_w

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
        mu, sigma0, w, c, delta = self._flow_params(b_vec, t)
        nu, g_mix = self._tail_params(b_vec, t)
        xi, dxdxi = self._invert(x, mu, sigma0, w, c, delta)
        return self._log_base_mix_1d(xi, nu, g_mix) - torch.log(dxdxi.clamp_min(1e-12))

    @torch.no_grad()
    def sample_bulk_proposal(
        self,
        cell_probs: torch.Tensor,
        n_samples: int,
        mu: torch.Tensor | float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        assert self._cached_flow is not None and self._cached_tail is not None, (
            "Call compute_log_z_and_weights before sample_bulk_proposal."
        )
        mu_f, s_f, w_f, c_f, d_f = self._cached_flow
        nu_f, g_f = self._cached_tail
        B, K, _ = mu_f.shape

        xi_g = torch.randn(B, K, n_samples, 1, device=mu_f.device, dtype=mu_f.dtype)
        nu_e = nu_f.unsqueeze(2).expand(B, K, n_samples, 1)
        half_nu = 0.5 * nu_e
        chi2 = torch.distributions.Gamma(half_nu, torch.full_like(half_nu, 0.5)).sample()
        xi_t = torch.randn_like(xi_g) * torch.rsqrt((chi2 / nu_e).clamp_min(1e-12))
        is_t = torch.rand(B, K, n_samples, 1, device=mu_f.device, dtype=mu_f.dtype) < g_f.unsqueeze(2)
        xi = torch.where(is_t, xi_t, xi_g).clamp(-500.0, 500.0)

        bulk_z, dxdxi_b = self._forward_transform_and_deriv(
            xi,
            mu_f.unsqueeze(2),
            s_f.unsqueeze(2),
            w_f.unsqueeze(2),
            c_f.unsqueeze(2),
            d_f.unsqueeze(2),
        )
        log_bulk_pdf = self._log_base_mix_1d(xi, nu_e, g_f.unsqueeze(2)) - torch.log(dxdxi_b.clamp_min(1e-12))

        def eval_log_pdf_fn(z: torch.Tensor) -> torch.Tensor:
            n_mid = z.ndim - 3
            mu_e = mu_f.view(B, K, *([1] * n_mid), 1)
            s_e = s_f.view(B, K, *([1] * n_mid), 1)
            w_e = w_f.view(B, K, *([1] * n_mid), self.n_radial)
            c_e = c_f.view(B, K, *([1] * n_mid), self.n_radial)
            d_e = d_f.view(B, K, *([1] * n_mid), self.n_radial)
            nu_z = nu_f.view(B, K, *([1] * n_mid), 1)
            g_z = g_f.view(B, K, *([1] * n_mid), 1)
            xi_z, dxdxi_z = self._invert(z, mu_e, s_e, w_e, c_e, d_e)
            return self._log_base_mix_1d(xi_z, nu_z, g_z) - torch.log(dxdxi_z.clamp_min(1e-12))

        return bulk_z, log_bulk_pdf, eval_log_pdf_fn


