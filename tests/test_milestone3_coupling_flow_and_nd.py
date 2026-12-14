"""Unit tests for Architecture B (AlphaConditionedCouplingFlow) and d-D Levy operators (Milestone 3)."""

from __future__ import annotations

import math

import numpy as np
import torch

from src.coupling_flow import (
    AlphaConditionedCouplingFlow,
    NDLevyScoreOperator,
    NDMixtureOperator,
    NDOperatorInputs,
    NDScorePINNOperator,
    analytical_nd_coupled_ou_1d_projection_pdf,
    compute_nd_effective_diffusion,
    compute_nd_log_pide_loss,
    compute_nd_outer_jump_rate,
    nd_levy_stable_c,
    simulate_nd_coupled_levy_sde_mc,
)
from src.levy_quadrature import compute_effective_diffusion, compute_outer_jump_rate, levy_stable_c1
from src.utils import set_seed


def _dummy_nd_phi(
    dim: int,
    params_list: list[list[float]],
    m0_val: float = 0.25,
    s0_val: float = 0.55,
    dtype: torch.dtype = torch.float64,
) -> NDOperatorInputs:
    B = len(params_list)
    m0 = torch.full((B, dim), m0_val, dtype=dtype)
    s0 = torch.full((B, dim), s0_val, dtype=dtype)
    return NDOperatorInputs(m0=m0, s0=s0, params=torch.tensor(params_list, dtype=dtype))


def test_nd_constants_reduce_to_1d_and_alpha2_limit() -> None:
    alphas = torch.tensor([1.15, 1.50, 1.75, 1.99999, 2.0], dtype=torch.float64)
    D = torch.full_like(alphas, 0.2)
    lam = torch.full_like(alphas, 0.4)
    eps = 0.05

    c1_nd = nd_levy_stable_c(alphas, d=1)
    c1_1d = levy_stable_c1(alphas)
    assert (c1_nd - c1_1d).abs().max().item() < 1e-12

    deff_nd = compute_nd_effective_diffusion(D, alphas, lam, eps, d=1)
    deff_1d = compute_effective_diffusion(D, alphas, lam, eps)
    assert (deff_nd - deff_1d).abs().max().item() < 1e-12

    rate_nd = compute_nd_outer_jump_rate(alphas, lam, eps, d=1)
    rate_1d = compute_outer_jump_rate(alphas, lam, eps)
    assert (rate_nd - rate_1d).abs().max().item() < 1e-11

    for d in (1, 4, 6):
        deff_d = compute_nd_effective_diffusion(D, alphas, lam, eps, d=d)
        assert torch.isfinite(deff_d).all()
        # Smooth recovery D_eff(alpha=2) = D + 2*lambda without 0/0 jump
        assert abs(float(deff_d[-1].item()) - (0.2 + 2.0 * 0.4)) < 1e-12
        assert abs(float(deff_d[-2].item()) - float(deff_d[-1].item())) < 2e-4


def test_coupling_flow_bijection_and_exact_jacobian_4d_6d() -> None:
    set_seed(42)
    for d in (4, 6):
        mdl = AlphaConditionedCouplingFlow(dim=d, n_layers=4, latent_dim=24, drift_degree_gamma=1).to(torch.float64)
        phi = _dummy_nd_phi(d, [[1.0, 0.5, 0.0, 0.2, 1.6, 0.3], [0.8, 0.3, 0.0, 0.15, 2.0, 0.0]], dtype=torch.float64)

        # 1. At t == 0, flow must recover exact Gaussian IC N(m0, diag(s0^2))
        t_zero = torch.zeros((2, 1, 1), dtype=torch.float64)
        x_ic = torch.randn((2, 1, 8, d), dtype=torch.float64)
        lp_pred = mdl.log_prob(x_ic, t_zero, phi)
        lp_true = (
            -0.5 * d * math.log(2.0 * math.pi)
            - torch.log(phi.s0).sum(dim=-1).view(2, 1, 1, 1)
            - 0.5 * (((x_ic - phi.m0.view(2, 1, 1, d)) / phi.s0.view(2, 1, 1, d)) ** 2).sum(dim=-1, keepdim=True)
        )
        assert (lp_pred - lp_true).abs().max().item() < 1e-10

        # 2. Check forward <-> inverse bijection and log_det against autograd.functional.jacobian
        t_pos = torch.tensor([[[0.85]], [[1.25]]], dtype=torch.float64)
        x_samp, log_px_samp = mdl.sample(6, t_pos, phi)
        assert x_samp.shape == (2, 1, 6, d)
        assert torch.isfinite(x_samp).all() and torch.isfinite(log_px_samp).all()

        # Verify change-of-variables Jacobian on a single point in b=0 via numerical/autograd jacobian
        phi0 = _dummy_nd_phi(d, [[1.0, 0.5, 0.0, 0.2, 1.6, 0.3]], dtype=torch.float64)
        t0 = torch.tensor([[[0.85]]], dtype=torch.float64)
        cond, t_gate, mu_t, sig_t, nu, pi_mix = mdl._time_conditioning(phi0, t0)
        z_pt = torch.randn((1, 1, 1, d), dtype=torch.float64)

        def forward_map(z_vec: torch.Tensor) -> torch.Tensor:
            return mdl.forward_from_z(z_vec.view(1, 1, 1, d), t0, phi0).view(d)

        x_pt = forward_map(z_pt.view(d)).view(1, 1, 1, d)
        jac = torch.autograd.functional.jacobian(forward_map, z_pt.view(d))
        _, exact_logabsdet_fwd = torch.linalg.slogdet(jac)

        # Pull back via inverse_to_z & verify exact z recovery, Jacobian, and log_prob matching
        z_rec, ld_inv, nu, pi_mix = mdl.inverse_to_z(x_pt, t0, phi0)
        assert (z_rec - z_pt).abs().max().item() < 1e-12
        assert abs(float(ld_inv.item()) + float(exact_logabsdet_fwd.item())) < 1e-11
        lp_direct = mdl.log_prob(x_pt, t0, phi0)
        lp_from_z = mdl._log_base_density(z_pt, nu, pi_mix) - exact_logabsdet_fwd
        assert abs(float(lp_direct.item()) - float(lp_from_z.item())) < 1e-11

        # 3. Verify normalization mass E_{q_norm}[p_hat / q_norm] == 1.0 using an inflated Cauchy proposal
        df = 2.0
        n_is = 12000
        g_is = torch.randn((1, 1, n_is, d), dtype=torch.float64)
        chi2_is = torch.distributions.Gamma(torch.full((1, 1, n_is, 1), 0.5 * df, dtype=torch.float64), torch.full((1, 1, n_is, 1), 0.5, dtype=torch.float64)).sample()
        scale_is = torch.rsqrt(chi2_is / df)
        x_is = phi0.m0.view(1, 1, 1, d) + 1.5 * g_is * scale_is
        r_sq = ((x_is - phi0.m0.view(1, 1, 1, d)) / 1.5).pow(2).sum(dim=-1, keepdim=True)
        log_q_is = (
            math.lgamma(0.5 * (d + df))
            - math.lgamma(0.5 * df)
            - 0.5 * d * (math.log(math.pi * df) + 2.0 * math.log(1.5))
            - 0.5 * (d + df) * torch.log1p(r_sq / df)
        )
        with torch.no_grad():
            log_p_is = mdl.log_prob(x_is, t0, phi0)
            ratios = torch.exp((log_p_is - log_q_is).clamp_max(30.0)).squeeze()
            mass_est = float(ratios.mean().item())
            se = float(ratios.std(unbiased=True).item() / math.sqrt(n_is))
            assert abs(mass_est - 1.0) < max(0.03, 4.0 * se), f"d={d} normalization error: {mass_est} +/- {se}"


def test_coupling_flow_radial_tail_slope_and_alpha2_continuity() -> None:
    set_seed(11)
    d = 4
    mdl = AlphaConditionedCouplingFlow(dim=d, n_layers=4, latent_dim=24, drift_degree_gamma=1).to(torch.float64)
    phi_heavy = _dummy_nd_phi(d, [[1.0, 0.5, 0.0, 0.2, 1.50, 0.35]], dtype=torch.float64)
    phi_near2 = _dummy_nd_phi(d, [[1.0, 0.5, 0.0, 0.2, 1.9999, 0.35]], dtype=torch.float64)
    phi_exact2 = _dummy_nd_phi(d, [[1.0, 0.5, 0.0, 0.2, 2.0000, 0.35]], dtype=torch.float64)
    t_eval = torch.tensor([[[1.0]]], dtype=torch.float64)

    radii = torch.exp(torch.linspace(math.log(25.0), math.log(100.0), 32, dtype=torch.float64))
    u_ray = torch.tensor([1.0, -0.5, 0.25, -0.5], dtype=torch.float64)
    u_ray = u_ray / u_ray.norm()
    x_ray = (radii[:, None] * u_ray[None, :]).view(1, 1, 32, d)

    with torch.no_grad():
        lp_heavy = mdl.log_prob(x_ray, t_eval, phi_heavy).squeeze().numpy()
        slope, _ = np.polyfit(np.log(radii.numpy()), lp_heavy, 1)
        expected = -(d + 1.50)
        assert abs(slope - expected) < 0.20, f"Radial tail slope {slope} vs expected {expected}"

        x_test = torch.randn((1, 1, 32, d), dtype=torch.float64)
        p_near2 = mdl.prob(x_test, t_eval, phi_near2)
        p_exact2 = mdl.prob(x_test, t_eval, phi_exact2)
        assert (p_near2 - p_exact2).abs().max().item() < 1e-4


def test_hutchinson_unbiased_against_exact_laplacian_and_backward_32() -> None:
    set_seed(7)
    d = 4
    mdl = AlphaConditionedCouplingFlow(dim=d, n_layers=3, latent_dim=16).to(torch.float64)
    phi = _dummy_nd_phi(d, [[1.0, 0.5, 0.0, 0.2, 1.6, 0.3]], dtype=torch.float64)
    x = torch.randn((1, 1, 6, d), dtype=torch.float64, requires_grad=True)
    t_exp = torch.full((1, 1, 6, 1), 0.7, dtype=torch.float64, requires_grad=True)
    ell = mdl.log_prob(x, t_exp, phi)
    dt_ell, grad_x = torch.autograd.grad(ell.sum(), [t_exp, x], create_graph=True)

    # Verify pointwise temporal derivative dt_ell matches finite differences across all M=6 points
    h_t = 1e-6
    with torch.no_grad():
        fd_dt = (mdl.log_prob(x.detach(), t_exp.detach() + h_t, phi) - mdl.log_prob(x.detach(), t_exp.detach() - h_t, phi)) / (2.0 * h_t)
    assert (dt_ell.detach() - fd_dt).abs().max().item() < 1e-5, "Pointwise dt_ell FD mismatch across M points!"

    lap_exact = torch.zeros_like(ell)
    for i in range(d):
        g_i = torch.autograd.grad(grad_x[..., i].sum(), x, create_graph=True, retain_graph=True)[0]
        lap_exact = lap_exact + g_i[..., i : i + 1]

    # Estimate Hutchinson mean over R=640 Rademacher probes
    R = 640
    hutch_samples = []
    for _ in range(R):
        v = (2.0 * torch.randint(0, 2, x.shape, dtype=torch.float64) - 1.0).detach()
        hvp = torch.autograd.grad((grad_x * v).sum(), x, retain_graph=True)[0]
        hutch_samples.append((hvp * v).sum(dim=-1, keepdim=True).detach())
    stack = torch.stack(hutch_samples, dim=0)  # (R, 1, 1, 6, 1)
    hutch_mean = stack.mean(dim=0)
    hutch_se = stack.std(dim=0, unbiased=True) / math.sqrt(R)
    z_err = ((hutch_mean - lap_exact.detach()).abs() / hutch_se.clamp_min(1e-8)).max().item()
    assert z_err < 3.5, f"Hutchinson Laplacian deviated {z_err} SE from exact Hessian trace!"

    # Verify float32 anomaly-free 2nd-order backward WITH extreme radial tail points (||x|| ~ 25)
    for lap_mode in ("hutchinson", "exact"):
        mdl32 = AlphaConditionedCouplingFlow(dim=4, n_layers=3, latent_dim=16)
        phi32 = _dummy_nd_phi(4, [[1.0, 0.5, 0.0, 0.2, 1.5, 0.35]], dtype=torch.float32)
        x_core = torch.randn((1, 2, 8, 4), dtype=torch.float32)
        x_tail = 12.0 * torch.randn((1, 2, 4, 4), dtype=torch.float32)
        x32 = torch.cat([x_core, x_tail], dim=2).requires_grad_(True)
        t32 = torch.tensor([[[0.3], [1.1]]], dtype=torch.float32, requires_grad=True)
        with torch.autograd.set_detect_anomaly(True):
            loss, _ = compute_nd_log_pide_loss(mdl32, x32, t32, phi32, laplacian_mode=lap_mode, n_hutchinson=2)
            assert torch.isfinite(loss).item(), f"Non-finite loss under {lap_mode}"
            loss.backward()
            for p in mdl32.parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad under {lap_mode}"


def test_nd_analytical_fourier_matches_kanter_sde_mc_4d() -> None:
    d = 4
    m0 = np.array([0.3, -0.2, 0.1, -0.4])
    s0 = np.array([0.5, 0.5, 0.5, 0.5])
    X = simulate_nd_coupled_levy_sde_mc(d, t=1.0, m0=m0, s0=s0, a=1.0, c_couple=0.5, b_nl=0.0, D=0.18, alpha=1.6, lambda_jump=0.35, n_paths=150_000, dt=0.015, seed=42)
    for u in (np.array([1.0, 0.0, 0.0, 0.0]), np.array([1.0, 1.0, 0.0, 0.0]) / math.sqrt(2.0)):
        proj = X @ u
        edges = np.linspace(-6.0, 6.0, 121)
        hist, _ = np.histogram(proj, bins=edges, density=True)
        mids = 0.5 * (edges[:-1] + edges[1:])
        pdf = analytical_nd_coupled_ou_1d_projection_pdf(mids, 1.0, u, m0, s0, 1.0, 0.5, 0.18, 1.6, 0.35)
        tv = 0.5 * float(np.trapezoid(np.abs(hist - pdf), mids))
        assert tv < 0.025, f"4D projection TV mismatch vs Kanter MC: {tv}"


def test_fractional_krnet_nd_fixed_cauchy_tail_and_ic() -> None:
    set_seed(17)
    d = 4
    mdl = AlphaConditionedCouplingFlow(dim=d, n_layers=3, latent_dim=20, drift_degree_gamma=1, use_student_t_base=True, fixed_tail_df=1.0).to(torch.float64)
    phi = _dummy_nd_phi(d, [[1.0, 0.5, 0.0, 0.2, 1.50, 0.35]], dtype=torch.float64)

    # Exact t=0 Gaussian IC recovery
    t_zero = torch.zeros((1, 1, 1), dtype=torch.float64)
    x_ic = torch.randn((1, 1, 10, d), dtype=torch.float64)
    lp_pred = mdl.log_prob(x_ic, t_zero, phi)
    lp_true = (
        -0.5 * d * math.log(2.0 * math.pi)
        - torch.log(phi.s0).sum(dim=-1).view(1, 1, 1, 1)
        - 0.5 * (((x_ic - phi.m0.view(1, 1, 1, d)) / phi.s0.view(1, 1, 1, d)) ** 2).sum(dim=-1, keepdim=True)
    )
    assert (lp_pred - lp_true).abs().max().item() < 1e-10

    # Fixed Cauchy radial tail exponent -(d + 1.0) = -5.0 regardless of alpha=1.5
    t_eval = torch.tensor([[[1.0]]], dtype=torch.float64)
    radii = torch.exp(torch.linspace(math.log(25.0), math.log(100.0), 28, dtype=torch.float64))
    u_ray = torch.tensor([1.0, -0.5, 0.25, -0.5], dtype=torch.float64)
    u_ray = u_ray / u_ray.norm()
    x_ray = (radii[:, None] * u_ray[None, :]).view(1, 1, 28, d)
    with torch.no_grad():
        lp_r = mdl.log_prob(x_ray, t_eval, phi).squeeze().numpy()
        slope, _ = np.polyfit(np.log(radii.numpy()), lp_r, 1)
        assert abs(slope - (-(d + 1.0))) < 0.20, f"Fractional-KRnet-ND radial slope {slope} vs {-(d + 1.0)}"

    # Anomaly-free float32 2nd-order backward
    mdl32 = AlphaConditionedCouplingFlow(dim=d, n_layers=3, latent_dim=16, fixed_tail_df=1.0)
    phi32 = _dummy_nd_phi(d, [[1.0, 0.5, 0.0, 0.2, 1.5, 0.35]], dtype=torch.float32)
    x32 = torch.cat([torch.randn((1, 2, 6, d)), 10.0 * torch.randn((1, 2, 4, d))], dim=2).requires_grad_(True)
    t32 = torch.tensor([[[0.3], [1.1]]], dtype=torch.float32, requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        loss, _ = compute_nd_log_pide_loss(mdl32, x32, t32, phi32, laplacian_mode="hutchinson", n_hutchinson=2)
        assert torch.isfinite(loss).item()
        loss.backward()
        for p in mdl32.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()


def test_nd_mixture_operator_invariants_marginal_and_autograd() -> None:
    set_seed(31)
    d = 4
    u_vec = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64) / math.sqrt(2.0)
    s_grid = np.linspace(-6.0, 6.0, 121)

    for use_st in (False, True):
        mdl = NDMixtureOperator(dim=d, n_components=8, latent_dim=16, use_student_t=use_st).to(torch.float64)
        phi = _dummy_nd_phi(d, [[1.1, 0.5, 0.0, 0.16, 1.55, 0.32]], dtype=torch.float64)

        # Exact t=0 Gaussian IC
        t0 = torch.zeros((1, 1, 1), dtype=torch.float64)
        x0 = torch.randn((1, 1, 12, d), dtype=torch.float64)
        lp_ic = mdl.log_prob(x0, t0, phi)
        lp_true_ic = (
            -0.5 * d * math.log(2.0 * math.pi)
            - torch.log(phi.s0).sum(dim=-1).view(1, 1, 1, 1)
            - 0.5 * (((x0 - phi.m0.view(1, 1, 1, d)) / phi.s0.view(1, 1, 1, d)) ** 2).sum(dim=-1, keepdim=True)
        )
        assert (lp_ic - lp_true_ic).abs().max().item() < 1e-10

        # Strict positivity + closed-form marginal_1d_pdf matches 100k MC draws
        t1 = torch.tensor([[[1.2]]], dtype=torch.float64)
        with torch.no_grad():
            x_s, lp_s = mdl.sample(100_000, t1, phi)
            assert torch.isfinite(lp_s).all() and torch.all(mdl.prob(x_s[:, :, :200, :], t1, phi) > 0.0)
            proj = (x_s.squeeze(0).squeeze(0).numpy() @ u_vec)
            edges = np.linspace(-6.0, 6.0, 121)
            hist, _ = np.histogram(proj, bins=edges, density=True)
            frac_in = float(np.mean((proj >= -6.0) & (proj <= 6.0)))
            mids = 0.5 * (edges[:-1] + edges[1:])
            pdf_exact = mdl.marginal_1d_pdf(mids, u_vec, 1.2, phi)
            tv = 0.5 * float(np.trapezoid(np.abs(hist * frac_in - pdf_exact), mids))
            assert tv < 0.015, f"NDMixtureOperator(st={use_st}) closed-form marginal TV vs sample MC too high: {tv}"

        # Float32 anomaly-free backward through d-D Log-PIDE loss
        mdl32 = NDMixtureOperator(dim=d, n_components=8, latent_dim=16, use_student_t=use_st)
        phi32 = _dummy_nd_phi(d, [[1.1, 0.5, 0.0, 0.16, 1.55, 0.32]], dtype=torch.float32)
        x32 = torch.cat([torch.randn((1, 2, 6, d)), 8.0 * torch.randn((1, 2, 4, d))], dim=2).requires_grad_(True)
        t32 = torch.tensor([[[0.3], [1.1]]], dtype=torch.float32, requires_grad=True)
        with torch.autograd.set_detect_anomaly(True):
            loss, _ = compute_nd_log_pide_loss(mdl32, x32, t32, phi32, laplacian_mode="hutchinson", n_hutchinson=2)
            assert torch.isfinite(loss).item()
            loss.backward()
            for p in mdl32.parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all()


def test_adaptive_t_flow_nd_and_score_pinn_nd_autograd() -> None:
    set_seed(53)
    d = 4
    mdl_at = AlphaConditionedCouplingFlow(
        dim=d, n_layers=3, latent_dim=16, use_student_t_base=True, learnable_tail_df=True
    ).to(torch.float64)
    mdl_sc = NDScorePINNOperator(dim=d, latent_dim=16, n_norm=128).to(torch.float64)
    phi = _dummy_nd_phi(d, [[1.0, 0.5, 0.0, 0.2, 1.5, 0.35]], dtype=torch.float64)

    t1 = torch.tensor([[[0.8]]], dtype=torch.float64)
    x_probe = torch.randn((1, 1, 16, d), dtype=torch.float64)
    with torch.no_grad():
        assert torch.all(mdl_at.prob(x_probe, t1, phi) > 0.0)
        assert torch.all(mdl_sc.prob(x_probe, t1, phi) > 0.0)
        # Adaptive-t-Flow-ND exact bijection consistency
        x_s, _ = mdl_at.sample(32, t1, phi)
        z_inv, _, _, _ = mdl_at.inverse_to_z(x_s, t1, phi)
        x_fwd = mdl_at.forward_from_z(z_inv, t1, phi)
        assert (x_fwd - x_s).abs().max().item() < 1e-10

    for cls, kw in (
        (AlphaConditionedCouplingFlow, dict(dim=d, n_layers=3, latent_dim=16, use_student_t_base=True, learnable_tail_df=True)),
        (NDScorePINNOperator, dict(dim=d, latent_dim=16, n_norm=96)),
    ):
        m32 = cls(**kw)
        phi32 = _dummy_nd_phi(d, [[1.0, 0.5, 0.0, 0.2, 1.5, 0.35]], dtype=torch.float32)
        x32 = torch.cat([torch.randn((1, 2, 6, d)), 6.0 * torch.randn((1, 2, 4, d))], dim=2).requires_grad_(True)
        t32 = torch.tensor([[[0.3], [1.1]]], dtype=torch.float32, requires_grad=True)
        with torch.autograd.set_detect_anomaly(True):
            loss, _ = compute_nd_log_pide_loss(m32, x32, t32, phi32, laplacian_mode="hutchinson", n_hutchinson=2)
            assert torch.isfinite(loss).item()
            loss.backward()
            for p in m32.parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all()


def test_nd_levy_score_operator_invariants_and_autograd() -> None:
    set_seed(79)
    d = 4
    mdl64 = NDLevyScoreOperator(dim=d, latent_dim=16, n_norm=192).to(torch.float64)
    phi64 = _dummy_nd_phi(d, [[1.0, 0.5, 0.0, 0.2, 1.5, 0.35]], dtype=torch.float64)

    # Exact t=0 Gaussian IC recovery (since pi_t=0 and path_integral=0 at t=0)
    t_zero = torch.zeros((1, 1, 1), dtype=torch.float64)
    x_ic = torch.randn((1, 1, 10, d), dtype=torch.float64)
    lp_ic = mdl64.log_prob(x_ic, t_zero, phi64)
    lp_true_ic = (
        -0.5 * d * math.log(2.0 * math.pi)
        - torch.log(phi64.s0).sum(dim=-1).view(1, 1, 1, 1)
        - 0.5 * (((x_ic - phi64.m0.view(1, 1, 1, d)) / phi64.s0.view(1, 1, 1, d)) ** 2).sum(dim=-1, keepdim=True)
    )
    assert (lp_ic - lp_true_ic).abs().max().item() < 1e-10

    # Independent float64 defensive IS whole-space normalization check at t=1.0
    t1 = torch.tensor([[[1.0]]], dtype=torch.float64)
    n_is = 4096
    g_m = torch.randn((n_is, d), dtype=torch.float64)
    g_c = torch.randn((n_is, d), dtype=torch.float64)
    chi1 = torch.randn((n_is, 1), dtype=torch.float64).abs().clamp_min(1e-5)
    z_all = torch.cat([g_m, g_c / chi1], dim=0)
    z_sq = (z_all * z_all).sum(dim=-1, keepdim=True)
    hd = 0.5 * float(d)
    lg = -hd * math.log(2.0 * math.pi) - 0.5 * z_sq
    lc = (math.lgamma(hd + 0.5) - 0.5 * math.log(math.pi) - hd * math.log(math.pi)) - (hd + 0.5) * torch.log1p(z_sq)
    lq = torch.logaddexp(math.log(0.5) + lg, math.log(0.5) + lc)
    with torch.no_grad():
        _, mu_m, sig_m, _, _ = mdl64._ref_conditioning(phi64, t1)
        x_m = mu_m.unsqueeze(2) + sig_m.unsqueeze(2) * z_all.view(1, 1, -1, d)
        p_probe = mdl64.prob(x_m[:, :, :128, :], t1, phi64)
        assert torch.all(p_probe > 0.0)
        lp_m = mdl64.log_prob(x_m, t1, phi64)
        ljac = torch.log(sig_m).sum(dim=-1, keepdim=True).unsqueeze(2)
        mass_est = float(torch.exp(lp_m + ljac - lq.view(1, 1, -1, 1)).mean().item())
        assert abs(mass_est - 1.0) < 0.04, f"NDLevyScoreOperator whole-space mass drift: {mass_est}"

    # Float32 second-order backward through compute_nd_log_pide_loss
    m32 = NDLevyScoreOperator(dim=d, latent_dim=16, n_norm=128)
    phi32 = _dummy_nd_phi(d, [[1.0, 0.5, 0.0, 0.2, 1.5, 0.35]], dtype=torch.float32)
    x32 = torch.cat([torch.randn((1, 2, 6, d)), 8.0 * torch.randn((1, 2, 4, d))], dim=2).requires_grad_(True)
    t32 = torch.tensor([[[0.3], [1.1]]], dtype=torch.float32, requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        loss, _ = compute_nd_log_pide_loss(m32, x32, t32, phi32, laplacian_mode="hutchinson", n_hutchinson=2)
        assert torch.isfinite(loss).item()
        loss.backward()
        for p in m32.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
