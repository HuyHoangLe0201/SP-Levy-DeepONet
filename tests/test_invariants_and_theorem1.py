"""Executable mathematical & invariant gate for SP-Levy-DeepONet (Milestone 1)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from src.compactification import (
    forward_u,
    inverse_x,
    log_abs_det_jacobian_x_wrt_u,
    log_pullback_envelope_and_jacobian,
    log_tail_envelope,
)
from src.levy_quadrature import (
    compute_effective_diffusion,
    compute_outer_jump_rate,
    estimate_nonlocal_dual_defensive_mis,
    estimate_nonlocal_naive,
    levy_stable_c1,
)
from src.losses import compute_gauge_centered_log_pide_residual
from src.models import BoxTruncatedGibbsDeepONet, CompactifiedGibbsDeepONet, OperatorInputs
from src.reference_solvers import (
    analytical_ou_pdf,
    exact_stationary_cauchy_ou_pdf,
    simulate_sde_cms_mc,
    solve_1d_levy_pide_crank_nicolson,
)
from src.utils import set_seed


def _make_dummy_phi(
    params_list: list[list[float]],
    num_sensors: int = 64,
    dtype: torch.dtype = torch.float32,
) -> OperatorInputs:
    xs = torch.linspace(-5.0, 5.0, num_sensors, dtype=dtype)
    B = len(params_list)
    p0 = torch.exp(-0.5 * (xs / 0.7) ** 2) / (math.sqrt(2.0 * math.pi) * 0.7)
    p0_batch = p0.unsqueeze(0).expand(B, num_sensors).clone()
    params = torch.tensor(params_list, dtype=dtype)
    return OperatorInputs(p0_sensors=p0_batch, params=params)


def test_stereographic_bijection_and_zero_nan_at_origin() -> None:
    x = torch.tensor([[-15.0], [-2.5], [0.0], [2.5], [15.0]], dtype=torch.float64, requires_grad=True)
    u = forward_u(x, mu=0.0, ell=2.0)
    assert torch.all(u.abs() < 1.0)
    x_rec = inverse_x(u, mu=0.0, ell=2.0)
    assert torch.allclose(x_rec, x, atol=1e-12, rtol=1e-12)

    # Verify Jacobian against float64 autograd
    u_nodes = torch.tensor([[-0.9], [-0.4], [0.0], [0.4], [0.9]], dtype=torch.float64, requires_grad=True)
    x_from_u = inverse_x(u_nodes, mu=0.0, ell=2.0)
    dx_du = torch.autograd.grad(x_from_u.sum(), u_nodes)[0]
    log_jac_auto = torch.log(dx_du.abs())
    log_jac_analytic = log_abs_det_jacobian_x_wrt_u(u_nodes, ell=2.0)
    assert torch.allclose(log_jac_analytic, log_jac_auto, atol=1e-12, rtol=1e-12)

    # Zero NaN in 1st and 2nd derivatives of u(x) and log_tail_envelope at exact origin x == 0
    x_zero = torch.zeros((4, 1), dtype=torch.float64, requires_grad=True)
    u_zero = forward_u(x_zero, mu=0.0, ell=2.0)
    du_dx = torch.autograd.grad(u_zero.sum(), x_zero, create_graph=True)[0]
    d2u_dx2 = torch.autograd.grad(du_dx.sum(), x_zero)[0]
    assert torch.isfinite(du_dx).all() and torch.isfinite(d2u_dx2).all()

    env = log_tail_envelope(
        x_zero,
        kappa=torch.full((4, 1), 3.5, dtype=torch.float64),
        beta_conf=torch.full((4, 1), 0.8, dtype=torch.float64),
        pi_tail=torch.tensor([[0.0], [0.2], [0.5], [0.0]], dtype=torch.float64),
    )
    denv_dx = torch.autograd.grad(env.sum(), x_zero, create_graph=True)[0]
    d2env_dx2 = torch.autograd.grad(denv_dx.sum(), x_zero)[0]
    assert torch.isfinite(denv_dx).all() and torch.isfinite(d2env_dx2).all()


def test_hard_positivity_and_whole_space_mass_conservation() -> None:
    set_seed(42)
    model = CompactifiedGibbsDeepONet(num_sensors=64, n_quadrature=128).to(torch.float64)
    phi = _make_dummy_phi(
        [
            [0.5, 1.0, 0.2, 1.3, 0.4],
            [-0.5, 1.2, 0.15, 1.5, 0.3],
            [0.0, 1.0, 0.3, 1.8, 0.2],
            [0.8, 0.8, 0.25, 2.0, 0.0],
        ],
        dtype=torch.float64,
    )
    t_eval = torch.tensor([[[0.2]], [[0.8]], [[1.4]], [[1.9]]], dtype=torch.float64)

    # Dense composite Gauss-Legendre quadrature directly in x-space over [-250, 250]
    panels = [(-250.0, -40.0), (-40.0, -8.0), (-8.0, 8.0), (8.0, 40.0), (40.0, 250.0)]
    gl_n, gl_w = np.polynomial.legendre.leggauss(128)
    xs_list, ws_list = [], []
    for a_p, b_p in panels:
        mid, half = 0.5 * (a_p + b_p), 0.5 * (b_p - a_p)
        xs_list.append(mid + half * gl_n)
        ws_list.append(half * gl_w)
    x_dense = torch.tensor(np.concatenate(xs_list), dtype=torch.float64).view(1, 1, -1, 1).expand(4, 1, -1, 1)
    w_dense = torch.tensor(np.concatenate(ws_list), dtype=torch.float64).view(1, 1, -1, 1)

    with torch.no_grad():
        log_p_vals = model.log_prob(x_dense, t_eval, phi)
        assert torch.isfinite(log_p_vals).all(), "Non-finite log_prob encountered!"
        p_vals = torch.exp(log_p_vals)
        # Heavy-tail rows (0, 1, 2) stay strictly > 0 even out to |x|=250; Gaussian row 3 stays > 0 on [-12, 12]
        assert torch.all(p_vals[:3] > 0.0), "Hard positivity violated on heavy-tail rows!"
        x_eval = torch.linspace(-12.0, 12.0, 201, dtype=torch.float64).view(1, 1, -1, 1).expand(4, 1, -1, 1)
        assert torch.all(model.prob(x_eval, t_eval, phi) > 0.0), "Hard positivity violated on [-12, 12]!"
        masses = (p_vals * w_dense).sum(dim=2).squeeze()
        max_err = (masses - 1.0).abs().max().item()
        assert max_err < 1e-4, f"Whole-space mass conservation error too large: {max_err}"


def test_tail_asymptotic_slope_and_alpha2_continuity() -> None:
    set_seed(42)
    model = CompactifiedGibbsDeepONet(
        num_sensors=64, n_quadrature=128, drift_degree_gamma=3, tail_exponent_correction=False
    ).to(torch.float64)
    # Test power-law slope at alpha=1.5, gamma=3 => kappa = 3.5 => tail slope = -(1 + 3.5) = -4.5
    phi_levy = _make_dummy_phi([[1.0, 1.0, 0.2, 1.5, 0.4]], dtype=torch.float64)
    t_eval = torch.tensor([[[1.0]]], dtype=torch.float64)
    x_tail = torch.logspace(math.log10(25.0), math.log10(80.0), 40, dtype=torch.float64).view(1, 1, -1, 1)
    with torch.no_grad():
        lp_tail = model.log_prob(x_tail, t_eval, phi_levy).squeeze().numpy()
    slope, _ = np.polyfit(np.log(x_tail.squeeze().numpy()), lp_tail, 1)
    assert abs(slope - (-4.5)) < 0.05, f"Expected slope -4.5, got {slope}"

    # Test pure Gaussian regime (alpha=2.0 or lambda=0.0): log_prob decays super-polynomially (quartic)
    phi_gauss = _make_dummy_phi([[1.0, 1.0, 0.2, 2.0, 0.0]], dtype=torch.float64)
    with torch.no_grad():
        lp_g = model.log_prob(torch.tensor([[[[5.0]], [[10.0]]]], dtype=torch.float64), t_eval, phi_gauss).squeeze()
    assert (lp_g[0] - lp_g[1]).item() > 50.0  # rapid confining decay

    # Test continuity as alpha -> 2.0^-
    alphas = [1.99, 1.999, 1.9999, 2.0]
    d_effs = []
    lps = []
    x_probe = torch.tensor([[[[2.5]]]], dtype=torch.float64)
    for a_val in alphas:
        phi_a = _make_dummy_phi([[1.0, 1.0, 0.2, a_val, 0.3]], dtype=torch.float64)
        d_effs.append(compute_effective_diffusion(torch.tensor(0.2, dtype=torch.float64), torch.tensor(a_val, dtype=torch.float64), torch.tensor(0.3, dtype=torch.float64), 0.05).item())
        with torch.no_grad():
            lps.append(model.log_prob(x_probe, t_eval, phi_a).item())
    assert abs(d_effs[-2] - d_effs[-1]) < 1e-3
    assert abs(lps[-2] - lps[-1]) < 1e-3


def test_gauge_invariance_and_time_derivative_exactness() -> None:
    set_seed(7)
    model = CompactifiedGibbsDeepONet(num_sensors=64, n_quadrature=128).to(torch.float64)
    phi = _make_dummy_phi([[0.5, 1.0, 0.25, 1.5, 0.3]], dtype=torch.float64)
    x = torch.linspace(-3.0, 3.0, 16, dtype=torch.float64).view(1, 1, 16, 1).requires_grad_(True)
    t_slice = torch.tensor([[[0.75]]], dtype=torch.float64, requires_grad=True)

    # 1. Verify dt_log_p matches central finite difference of log_prob(x, t) to < 1e-8
    torch.manual_seed(123)
    res1, aux1 = compute_gauge_centered_log_pide_residual(model, x, t_slice, phi, eps=0.05, n_local=32, n_bulk=32)
    h = 1e-5
    with torch.no_grad():
        lp_plus = model.log_prob(x.detach(), torch.tensor([[[0.75 + h]]], dtype=torch.float64), phi)
        lp_minus = model.log_prob(x.detach(), torch.tensor([[[0.75 - h]]], dtype=torch.float64), phi)
        dt_fd = (lp_plus - lp_minus) / (2.0 * h)
    err_dt = (aux1["dt_log_p"] - dt_fd).abs().max().item()
    assert err_dt < 1e-8, f"Gauge-centered dt_log_p mismatch vs finite diff: {err_dt}"

    # 2. Verify exact Gauge invariance under time-dependent shift s_raw -> s_raw + 3.0 * sin(2*t)
    orig_raw = model.raw_log_density
    orig_z = model.compute_log_z_and_weights

    def shifted_raw(x_in, t_in, phi_in, b_vec=None, env_params=None):
        return orig_raw(x_in, t_in, phi_in, b_vec=b_vec, env_params=env_params) + 3.0 * torch.sin(2.0 * t_in)

    def shifted_z(t_in, phi_in, b_vec=None):
        lz, cp = orig_z(t_in, phi_in, b_vec=b_vec)
        return lz + 3.0 * torch.sin(2.0 * t_in), cp

    model.raw_log_density = shifted_raw  # type: ignore[method-assign]
    model.compute_log_z_and_weights = shifted_z  # type: ignore[method-assign]
    torch.manual_seed(123)
    res2, aux2 = compute_gauge_centered_log_pide_residual(model, x, t_slice, phi, eps=0.05, n_local=32, n_bulk=32)
    assert torch.allclose(aux1["log_px"], aux2["log_px"], atol=1e-10)
    assert torch.allclose(aux1["dt_log_p"], aux2["dt_log_p"], atol=1e-10)
    assert torch.allclose(res1, res2, atol=1e-9)


def test_analytical_pide_residual_zero_on_exact_solutions() -> None:
    # (a) Exact transient 1D Gaussian OU: dX = -ou_rate * X dt + sqrt(D) dW
    ou_rate, D, s0 = 1.0, 0.4, 0.5
    t_val = 0.6
    var_t = (s0 ** 2) * math.exp(-2.0 * ou_rate * t_val) + (D / (2.0 * ou_rate)) * (1.0 - math.exp(-2.0 * ou_rate * t_val))

    def log_gauss_ou(x_in: torch.Tensor, t_in: torch.Tensor) -> torch.Tensor:
        vt = (s0 ** 2) * torch.exp(-2.0 * ou_rate * t_in) + (D / (2.0 * ou_rate)) * (1.0 - torch.exp(-2.0 * ou_rate * t_in))
        return -0.5 * torch.log(2.0 * math.pi * vt) - 0.5 * (x_in ** 2) / vt

    x_g = torch.linspace(-3.0, 3.0, 20, dtype=torch.float64, requires_grad=True)
    t_g = torch.full_like(x_g, t_val).requires_grad_(True)
    lp_g = log_gauss_ou(x_g, t_g)
    dt_g = torch.autograd.grad(lp_g.sum(), t_g, create_graph=True)[0]
    dx_g = torch.autograd.grad(lp_g.sum(), x_g, create_graph=True)[0]
    d2x_g = torch.autograd.grad(dx_g.sum(), x_g)[0]
    res_gauss = dt_g + (-ou_rate) + (-ou_rate * x_g) * dx_g - 0.5 * D * (d2x_g + dx_g ** 2)
    assert res_gauss.abs().max().item() < 1e-12

    # (b) Exact stationary Cauchy OU: dX = -ou_rate * X dt + lam dL^1 => p_inf = gamma_C / (pi * (x^2 + gamma_C^2))
    lam = 0.3
    gamma_c = lam / ou_rate
    eps = 0.04
    x_c = torch.tensor([-4.0, -1.5, 0.0, 1.5, 4.0], dtype=torch.float64, requires_grad=True).view(1, 1, 5, 1)
    log_pc = torch.log(torch.tensor(gamma_c / math.pi, dtype=torch.float64)) - torch.log(x_c ** 2 + gamma_c ** 2)
    dx_c = torch.autograd.grad(log_pc.sum(), x_c, create_graph=True)[0]
    d2x_c = torch.autograd.grad(dx_c.sum(), x_c)[0]

    alpha_t = torch.full((1, 1, 1, 1), 1.0, dtype=torch.float64)
    lam_t = torch.full((1, 1, 1, 1), lam, dtype=torch.float64)
    d_eff = compute_effective_diffusion(torch.zeros_like(alpha_t), alpha_t, lam_t, eps=eps)
    local_part = (-ou_rate) + (-ou_rate * x_c) * dx_c - 0.5 * d_eff * (d2x_c + dx_c ** 2)

    # Draw 400 independent MC realizations of Dual-Defensive MIS to check unbiasedness around 0
    n_mc = 400
    x_cb = x_c.expand(n_mc, 1, 5, 1)
    log_pcb = log_pc.expand(n_mc, 1, 5, 1)
    alpha_tb = alpha_t.expand(n_mc, 1, 1, 1)
    lam_tb = lam_t.expand(n_mc, 1, 1, 1)

    set_seed(42)
    u_cauchy = torch.rand((n_mc, 1, 128, 1), dtype=torch.float64).clamp(1e-7, 1.0 - 1e-7)
    bulk_z = gamma_c * torch.tan(math.pi * (u_cauchy - 0.5))

    def log_cauchy_fn(z):
        return torch.log(torch.tensor(gamma_c / math.pi, dtype=torch.float64)) - torch.log(z ** 2 + gamma_c ** 2)

    log_p_bulk = log_cauchy_fn(bulk_z)
    nonlocal_part = estimate_nonlocal_dual_defensive_mis(
        log_p_fn=log_cauchy_fn,
        x=x_cb,
        log_px=log_pcb,
        alpha=alpha_tb,
        lambda_jump=lam_tb,
        eps=eps,
        bulk_z=bulk_z,
        log_bulk_proposal_z=log_p_bulk,
        log_p_bulk_z=log_p_bulk,
        n_local=128,
        omega=0.5,
        antithetic=True,
        log_bulk_proposal_fn=log_cauchy_fn,
    )
    mean_res_cauchy = (local_part - nonlocal_part.mean(dim=0, keepdim=True)).abs().max().item()
    assert mean_res_cauchy < 1e-2, f"Cauchy stationary PIDE mean residual too high: {mean_res_cauchy}"


def test_theorem1_mis_unbiasedness_and_uniform_tail_variance() -> None:
    set_seed(42)
    alpha = 1.5
    lam = 0.3
    eps = 0.05
    kappa = alpha  # OU tail: p(x) ~ |x|^{-(1 + alpha)} = |x|^{-2.5}
    # Student-t_alpha density with scale ell=1.0 has exact |x|^{-(1+alpha)} tail and known closed-form normalization!
    ell = 1.0
    log_norm = torch.lgamma(torch.tensor(0.5 * (alpha + 1.0), dtype=torch.float64)) - torch.lgamma(
        torch.tensor(0.5 * alpha, dtype=torch.float64)
    ) - 0.5 * math.log(alpha * math.pi) - math.log(ell)

    def log_student_t(z: torch.Tensor) -> torch.Tensor:
        return log_norm - 0.5 * (alpha + 1.0) * torch.log1p((z / ell) ** 2 / alpha)

    # Deterministic quadrature reference at x in [0.5, 4.0, 8.0, 14.0]
    x_probes = np.array([0.5, 4.0, 8.0, 14.0], dtype=np.float64)
    c1 = levy_stable_c1(torch.tensor(alpha, dtype=torch.float64)).item()
    lambda_eps = compute_outer_jump_rate(
        torch.tensor(alpha, dtype=torch.float64), torch.tensor(lam, dtype=torch.float64), eps
    ).item()

    ref_vals = []
    gl_n, gl_w = np.polynomial.legendre.leggauss(128)
    for xv in x_probes:
        px = math.exp(log_student_t(torch.tensor(xv, dtype=torch.float64)).item())
        # Integrate directly in z-space resolving both the bulk peak around 0 and singularity edges xv +/- eps
        cuts = sorted([-1000.0, -30.0, -3.0, 3.0, xv - eps, xv + eps, 30.0, 1000.0])
        total_int = 0.0
        for a_z, b_z in zip(cuts[:-1], cuts[1:]):
            if abs(0.5 * (a_z + b_z) - xv) < eps:
                continue
            z_pts = 0.5 * (a_z + b_z) + 0.5 * (b_z - a_z) * gl_n
            w_pts = 0.5 * (b_z - a_z) * gl_w
            pz = np.exp(log_student_t(torch.tensor(z_pts, dtype=torch.float64)).numpy())
            nu = lam * c1 * (np.abs(z_pts - xv) ** (-1.0 - alpha))
            total_int += float(np.sum((pz / px - 1.0) * nu * w_pts))
        ref_vals.append(total_int)

    # Run 400 independent trials comparing Naive (N=128) vs Dual-Defensive MIS (N1=64, N2=64)
    n_trials = 400
    x_t = torch.tensor(x_probes, dtype=torch.float64).view(1, 1, 4, 1).expand(n_trials, 1, 4, 1)
    log_px = log_student_t(x_t)
    alpha_t = torch.full((n_trials, 1, 1, 1), alpha, dtype=torch.float64)
    lam_t = torch.full((n_trials, 1, 1, 1), lam, dtype=torch.float64)

    naive_ests = estimate_nonlocal_naive(log_student_t, x_t, log_px, alpha_t, lam_t, eps, n_samples=128).squeeze()

    # Exact Student-t bulk samples via scipy/torch Normal/Gamma representation
    chi2_draw = torch.distributions.Chi2(torch.tensor(alpha, dtype=torch.float64)).sample((n_trials, 1, 64, 1))
    z_norm = torch.randn((n_trials, 1, 64, 1), dtype=torch.float64)
    bulk_z = z_norm * torch.sqrt(alpha / chi2_draw)
    log_bulk_p = log_student_t(bulk_z)

    mis_ests = estimate_nonlocal_dual_defensive_mis(
        log_p_fn=log_student_t,
        x=x_t,
        log_px=log_px,
        alpha=alpha_t,
        lambda_jump=lam_t,
        eps=eps,
        bulk_z=bulk_z,
        log_bulk_proposal_z=log_bulk_p,
        log_p_bulk_z=log_bulk_p,
        n_local=64,
        omega=0.5,
        antithetic=True,
        log_bulk_proposal_fn=log_student_t,
    ).squeeze()

    mis_means = mis_ests.mean(dim=0).numpy()
    for i, (m_est, m_ref) in enumerate(zip(mis_means, ref_vals)):
        assert abs(m_est - m_ref) / max(abs(m_ref), 1.0) < 0.05, f"Unbiasedness check failed at x={x_probes[i]}: {m_est} vs {m_ref}"

    # Verify Theorem 1 at far tail x = 14.0: CV^2_MIS << CV^2_naive
    g_true_14 = ref_vals[-1] + lambda_eps
    cv2_naive_14 = float(naive_ests[:, -1].var(unbiased=True).item()) / (g_true_14 ** 2)
    cv2_mis_14 = float(mis_ests[:, -1].var(unbiased=True).item()) / (g_true_14 ** 2)
    assert cv2_mis_14 < 0.02 * cv2_naive_14, f"Theorem 1 variance reduction failed: MIS={cv2_mis_14}, Naive={cv2_naive_14}"


def test_duffing_pide_solver_matches_cms_monte_carlo() -> None:
    a, b, D, alpha, lam = 1.0, 1.0, 0.2, 1.5, 0.3
    t_final = 1.2
    s0 = 0.6

    def p0_fn(x):
        return np.exp(-0.5 * (x / s0) ** 2) / (math.sqrt(2.0 * math.pi) * s0)

    x_grid, res = solve_1d_levy_pide_crank_nicolson(
        p0_fn=p0_fn, a=a, b=b, D=D, alpha=alpha, lambda_jump=lam,
        t_eval=[t_final], x_max=16.0, nx=641, dt=0.004,
    )
    p_pide = res[t_final]
    assert abs(np.trapezoid(p_pide, x_grid) - 1.0) < 1e-6

    rng = np.random.default_rng(42)
    x0_mc = rng.normal(0.0, s0, size=200_000)
    x_mc = simulate_sde_cms_mc(x0_mc, a=a, b=b, D=D, alpha=alpha, lambda_jump=lam, t_final=t_final, dt=0.004, seed=42)

    edges = np.linspace(-6.0, 6.0, 121)
    centers = 0.5 * (edges[:-1] + edges[1:])
    hist_mc, _ = np.histogram(x_mc, bins=edges, density=True)
    # Scale hist_mc by fraction inside [-6, 6] to match absolute PDF values
    frac_in = np.mean((x_mc >= -6.0) & (x_mc <= 6.0))
    pdf_mc = hist_mc * frac_in
    p_pide_c = np.interp(centers, x_grid, p_pide)
    tv = 0.5 * float(np.trapezoid(np.abs(p_pide_c - pdf_mc), centers))
    assert tv < 0.015, f"PIDE vs CMS Monte Carlo TV too large: {tv}"


def test_float32_second_order_backward_no_nan() -> None:
    set_seed(42)
    model = CompactifiedGibbsDeepONet(
        num_sensors=64,
        branch_hidden_dims=[64, 64],
        trunk_hidden_dims=[64, 64],
        latent_dim=32,
        fourier_features=16,
        drift_degree_gamma=3,
        t_max=2.0,
        n_quadrature=128,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    # Mixed Gaussian (alpha=2.0, lam=0.0) and heavy-tail Levy (alpha=1.4, lam=0.35)
    phi = _make_dummy_phi(
        [
            [0.5, 1.0, 0.25, 2.0, 0.0],
            [-0.4, 1.2, 0.15, 1.4, 0.35],
            [1.0, 1.0, 0.20, 1.5, 0.30],
            [0.0, 0.8, 0.30, 2.0, 0.0],
        ],
        dtype=torch.float32,
    )
    x = torch.linspace(-10.0, 10.0, 24, dtype=torch.float32).view(1, 1, 24, 1).expand(4, 3, 24, 1).clone()
    t_slice = torch.tensor([0.2, 0.9, 1.8], dtype=torch.float32).view(1, 3, 1).expand(4, 3, 1).clone()

    with torch.autograd.set_detect_anomaly(True):
        for _ in range(3):
            opt.zero_grad()
            res, _ = compute_gauge_centered_log_pide_residual(
                model, x.clone().requires_grad_(True), t_slice.clone().requires_grad_(True),
                phi, eps=0.05, n_local=16, n_bulk=16, gauge_centering=True,
            )
            loss = torch.nn.functional.huber_loss(res, torch.zeros_like(res), delta=5.0)
            assert torch.isfinite(loss).item()
            loss.backward()
            for p in model.parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), "NaN/Inf gradient detected in float32 backward!"
            opt.step()


def test_analytical_ou_fourier_tail_monotonic_and_exact() -> None:
    ou_rate, D, alpha, lam, t_val = 1.0, 0.15, 1.5, 0.30, 1.5
    x_mono = np.linspace(2.0, 15.0, 50)
    p_mono = analytical_ou_pdf(x_mono, t=t_val, ou_rate=ou_rate, D=D, alpha=alpha, lambda_jump=lam)
    assert np.all(p_mono > 0.0)
    assert np.all(np.diff(p_mono) < 0.0), "Fourier OU tail must be strictly monotonic without aliasing oscillations!"

    x_far = np.array([25.0])
    p_far = analytical_ou_pdf(x_far, t=t_val, ou_rate=ou_rate, D=D, alpha=alpha, lambda_jump=lam)[0]
    sig_l_alpha = (lam / (alpha * ou_rate)) * (1.0 - math.exp(-alpha * ou_rate * t_val))
    c1 = levy_stable_c1(torch.tensor(alpha, dtype=torch.float64)).item()
    p_asymp = sig_l_alpha * c1 * (25.0 ** (-(1.0 + alpha)))
    assert abs(p_far - p_asymp) / p_asymp < 0.05, f"Tail mismatch at x=25: {p_far} vs {p_asymp}"


def test_box_truncated_masking_and_nd_log_prob_shapes() -> None:
    set_seed(42)
    phi = _make_dummy_phi([[1.0, 1.0, 0.2, 1.5, 0.3], [0.5, 1.0, 0.25, 2.0, 0.0]], dtype=torch.float32)
    m_sp = CompactifiedGibbsDeepONet(num_sensors=64, branch_hidden_dims=[32], trunk_hidden_dims=[32], latent_dim=16, fourier_features=8, n_quadrature=64)
    m_box = BoxTruncatedGibbsDeepONet(num_sensors=64, branch_hidden_dims=[32], trunk_hidden_dims=[32], latent_dim=16, fourier_features=8, box_half_width=4.0, n_quadrature=64)
    assert not any("tail_head" in k or "ic_beta_head" in k for k in m_box.state_dict())

    # 4D and 5D matching t shapes must succeed without ValueError
    t3 = torch.tensor([[[0.5], [1.2]]], dtype=torch.float32).expand(2, 2, 1)
    x4 = torch.tensor([-6.0, -2.0, 0.0, 2.0, 6.0], dtype=torch.float32).view(1, 1, 5, 1).expand(2, 2, 5, 1)
    t4 = t3.unsqueeze(2).expand_as(x4)
    x5 = x4.unsqueeze(3).expand(2, 2, 5, 3, 1)
    t5 = t4.unsqueeze(3).expand_as(x5)
    with torch.no_grad():
        assert torch.allclose(m_sp.log_prob(x4, t3, phi), m_sp.log_prob(x4, t4, phi), atol=1e-5, rtol=1e-5)
        assert torch.allclose(m_sp.log_prob(x5, t3, phi), m_sp.log_prob(x5, t5, phi), atol=1e-5, rtol=1e-5)
        lp_box4 = m_box.log_prob(x4, t4, phi)
        lp_box5 = m_box.log_prob(x5, t5, phi)
        assert torch.allclose(m_box.log_prob(x4, t3, phi), lp_box4, atol=1e-6)
        assert lp_box5.shape == x5.shape
        # Strict masking outside [-box_half_width, box_half_width]
        assert torch.all(lp_box4[:, :, [0, 4], :] <= -1e8)
        p_box4 = m_box.prob(x4, t4, phi)
        assert torch.all(p_box4[:, :, [0, 4], :] == 0.0)
        assert torch.all(p_box4[:, :, [1, 2, 3], :] > 0.0)

    # float32 alpha == 2.0 roundoff guard
    a2 = torch.tensor([2.0], dtype=torch.float32)
    c1_32 = levy_stable_c1(a2)
    l_eps_32 = compute_outer_jump_rate(a2, torch.tensor([0.5], dtype=torch.float32), 0.05)
    assert c1_32.item() == 0.0 and l_eps_32.item() == 0.0
