"""Unit tests for Proposition 1.2 baselines & Asymmetric Kou Jump-Diffusion (Milestone 2)."""

from __future__ import annotations

import math

import numpy as np
import torch

from src.baselines import (
    AdaptiveStudentTFlowOperator,
    CauchyBaseFlowOperator,
    GMDOperator,
    GaussianBaseFlowOperator,
    LevyScorePINNOperator,
    SMMOperator,
    ScorePINNOperator,
    SingleInstanceLogPINN,
)
from src.kou_quadrature import (
    AsymmetricKouGibbsDeepONet,
    KouOperatorInputs,
    analytical_kou_ou_pdf,
    compute_kou_log_pide_residual,
    estimate_kou_nonlocal_mis,
    log_kou_jump_density,
    simulate_kou_ou_sde_mc,
)
from src.losses import compute_gauge_centered_log_pide_residual
from src.models import OperatorInputs
from src.utils import set_seed


def _dummy_phi(params_list: list[list[float]], dtype: torch.dtype = torch.float32) -> OperatorInputs:
    xs = torch.linspace(-5.0, 5.0, 64, dtype=dtype)
    p0 = torch.exp(-0.5 * (xs / 0.6) ** 2) / (math.sqrt(2.0 * math.pi) * 0.6)
    p0_b = p0.unsqueeze(0).expand(len(params_list), 64).clone()
    return OperatorInputs(p0_sensors=p0_b, params=torch.tensor(params_list, dtype=dtype))


def _dummy_kou_phi(params_list: list[list[float]], dtype: torch.dtype = torch.float32) -> KouOperatorInputs:
    xs = torch.linspace(-5.0, 5.0, 64, dtype=dtype)
    p0 = torch.exp(-0.5 * (xs / 0.6) ** 2) / (math.sqrt(2.0 * math.pi) * 0.6)
    p0_b = p0.unsqueeze(0).expand(len(params_list), 64).clone()
    return KouOperatorInputs(p0_sensors=p0_b, params=torch.tensor(params_list, dtype=dtype))


def test_gmd_and_gaussian_flow_conservation_and_autograd() -> None:
    set_seed(42)
    phi = _dummy_phi([[1.0, 1.0, 0.2, 1.5, 0.3], [-0.5, 1.2, 0.25, 2.0, 0.0]], dtype=torch.float64)
    x_grid = torch.linspace(-25.0, 25.0, 1001, dtype=torch.float64).view(1, 1, -1, 1).expand(2, 1, -1, 1)
    t_eval = torch.tensor([[[0.75]], [[1.4]]], dtype=torch.float64)

    for cls in (GMDOperator, GaussianBaseFlowOperator):
        mdl = cls(num_sensors=64, branch_hidden_dims=[32], trunk_hidden_dims=[32], latent_dim=16).to(torch.float64)
        with torch.no_grad():
            p_vals = mdl.prob(x_grid, t_eval, phi)
            assert torch.all(p_vals > 0.0), f"{cls.__name__} must stay strictly positive!"
            masses = torch.trapezoid(p_vals.squeeze(-1), x_grid.squeeze(-1), dim=-1)
            assert (masses - 1.0).abs().max().item() < 1e-5, f"{cls.__name__} mass error: {masses}"

            # Proposition 1.2 sub-Gaussian tail drop-off: rapid super-exponential decay O(e^{-c x^2})
            lp_tail = mdl.log_prob(
                torch.tensor([10.0, 20.0], dtype=torch.float64).view(1, 1, 2, 1).expand(2, 1, 2, 1), t_eval, phi
            ).squeeze()
            assert (lp_tail[:, 0] - lp_tail[:, 1]).min().item() > 25.0

        # Verify 1st & 2nd autograd derivatives against central finite differences
        x_pr = torch.tensor([-1.1, 0.3, 1.4], dtype=torch.float64).view(1, 1, 3, 1).expand(2, 1, 3, 1).clone().requires_grad_(True)
        t_pr = t_eval.clone().requires_grad_(True)
        lp = mdl.log_prob(x_pr, t_pr, phi)
        dl_dx = torch.autograd.grad(lp.sum(), x_pr, create_graph=True)[0]
        d2l_dx2 = torch.autograd.grad(dl_dx.sum(), x_pr, create_graph=True)[0]
        dl_dt = torch.autograd.grad(lp.sum(), t_pr)[0]

        h = 1e-5
        with torch.no_grad():
            lp_xp = mdl.log_prob(x_pr.detach() + h, t_pr.detach(), phi)
            lp_xm = mdl.log_prob(x_pr.detach() - h, t_pr.detach(), phi)
            lp_x0 = mdl.log_prob(x_pr.detach(), t_pr.detach(), phi)
            fd_dx = (lp_xp - lp_xm) / (2.0 * h)
            fd_d2x = (lp_xp - 2.0 * lp_x0 + lp_xm) / (h * h)
            lp_tp = mdl.log_prob(x_pr.detach(), t_pr.detach() + h, phi)
            lp_tm = mdl.log_prob(x_pr.detach(), t_pr.detach() - h, phi)
            fd_dt = (lp_tp - lp_tm).sum(dim=2) / (2.0 * h)

        assert (dl_dx - fd_dx).abs().max().item() < 1e-4, f"{cls.__name__} dl_dx FD mismatch"
        assert (d2l_dx2 - fd_d2x).abs().max().item() < 1e-3, f"{cls.__name__} d2l_dx2 FD mismatch"
        assert (dl_dt.sum() - fd_dt.sum()).abs().item() < 1e-4, f"{cls.__name__} dl_dt FD mismatch"

    # Also verify compute_gauge_centered_log_pide_residual works end-to-end on both + SingleInstanceLogPINN
    for mdl in (
        GMDOperator(num_sensors=64, branch_hidden_dims=[32], trunk_hidden_dims=[32], latent_dim=16),
        GaussianBaseFlowOperator(num_sensors=64, branch_hidden_dims=[32], trunk_hidden_dims=[32], latent_dim=16),
        SingleInstanceLogPINN(hidden_dims=[32, 32], fourier_features=8, n_quadrature=64),
    ):
        phi32 = _dummy_phi([[1.0, 1.0, 0.2, 1.5, 0.3], [-0.5, 1.2, 0.25, 2.0, 0.0]], dtype=torch.float32)
        if isinstance(mdl, SingleInstanceLogPINN):
            phi32 = _dummy_phi([[1.0, 1.0, 0.2, 1.5, 0.3]], dtype=torch.float32)
            xs = torch.linspace(-3.0, 3.0, 8, dtype=torch.float32).view(1, 1, 8, 1).requires_grad_(True)
            ts = torch.tensor([[[0.75]]], dtype=torch.float32, requires_grad=True)
        else:
            xs = torch.linspace(-3.0, 3.0, 8, dtype=torch.float32).view(1, 1, 8, 1).expand(2, 1, 8, 1).clone().requires_grad_(True)
            ts = torch.tensor([[[0.75]], [[1.2]]], dtype=torch.float32, requires_grad=True)
        res, _ = compute_gauge_centered_log_pide_residual(mdl, xs, ts, phi32, eps=0.05, n_local=8, n_bulk=12)
        assert torch.isfinite(res).all()
        res.pow(2).mean().backward()


def test_analytical_kou_fourier_matches_exact_sde_mc() -> None:
    a, D, lam, p_up, ep, em, t_val = -1.0, 0.12, 0.85, 0.78, 2.2, 4.2, 1.2
    x_grid = np.linspace(-8.0, 8.0, 401)
    pdf_fourier = analytical_kou_ou_pdf(x_grid, t_val, a, D, lam, p_up, ep, em, m0=0.0, s0=0.6)
    mass = float(np.trapezoid(pdf_fourier, x_grid))
    assert abs(mass - 1.0) < 1e-3, f"Kou Fourier mass on [-8, 8] error: {mass}"

    # Verify positive right skewness (p_up=0.78, eta_+=2.2 < eta_-=4.2 => right tail >> left tail)
    assert pdf_fourier[np.argmin(np.abs(x_grid - 4.0))] > 5.0 * pdf_fourier[np.argmin(np.abs(x_grid + 4.0))]

    rng = np.random.default_rng(42)
    x0 = rng.normal(0.0, 0.6, size=600_000)
    x_mc = simulate_kou_ou_sde_mc(x0, a, D, lam, p_up, ep, em, t_final=t_val, seed=42)
    edges = np.linspace(-6.0, 6.0, 121)
    centers = 0.5 * (edges[:-1] + edges[1:])
    hist, _ = np.histogram(x_mc, bins=edges, density=True)
    pdf_mc = hist * np.mean((x_mc >= -6.0) & (x_mc <= 6.0))
    pdf_ref_c = analytical_kou_ou_pdf(centers, t_val, a, D, lam, p_up, ep, em, m0=0.0, s0=0.6)
    tv = 0.5 * float(np.trapezoid(np.abs(pdf_mc - pdf_ref_c), centers))
    assert tv < 0.02, f"Kou Fourier vs exact MC TV={tv}"


def test_kou_mis_unbiasedness_and_variance_reduction() -> None:
    set_seed(7)
    lam_v, p_up_v, ep_v, em_v = 0.85, 0.75, 2.2, 4.0
    t_val = 1.0
    m0, s0 = 0.0, 0.6
    # Analytical Gaussian+tail density test function p(x) matched to Kou OU tails
    def log_p_probe(z: torch.Tensor) -> torch.Tensor:
        az = z.abs()
        lg = -0.5 * (z / 0.25) ** 2 - math.log(math.sqrt(2.0 * math.pi) * 0.25)
        lpos = math.log(0.18) - ep_v * z.clamp_min(0.0) - (em_v + 1.5) * (-z).clamp_min(0.0)
        lneg = math.log(0.08) - em_v * (-z).clamp_min(0.0) - (ep_v + 1.5) * z.clamp_min(0.0)
        return torch.logaddexp(lg, torch.logaddexp(lpos, lneg))

    x_probe = torch.tensor([-3.5, 0.0, 6.0], dtype=torch.float64).view(1, 1, 3, 1)
    log_px = log_p_probe(x_probe)
    # Deterministic quadrature ground truth I_Kou[p]/p
    z_q = torch.linspace(-18.0, 18.0, 3601, dtype=torch.float64)
    dz = z_q[1] - z_q[0]
    lp_q = log_p_probe(z_q)
    true_vals = []
    exact_naive_var = []
    for x0 in (-3.5, 0.0, 6.0):
        y_q = x0 - z_q
        lnu_q = log_kou_jump_density(y_q, torch.tensor(p_up_v, dtype=torch.float64), torch.tensor(ep_v, dtype=torch.float64), torch.tensor(em_v, dtype=torch.float64))
        ratio_x0 = torch.exp(lp_q - log_p_probe(torch.tensor(x0, dtype=torch.float64)))
        mean_val = (ratio_x0 * torch.exp(lnu_q)).sum() * dz
        sec_moment = ((ratio_x0 ** 2) * torch.exp(lnu_q)).sum() * dz
        true_vals.append(lam_v * (mean_val.item() - 1.0))
        exact_naive_var.append((lam_v ** 2) * max((sec_moment - mean_val ** 2).item(), 0.0) / 64.0)
    true_t = torch.tensor(true_vals, dtype=torch.float64)
    exact_naive_var_arr = np.asarray(exact_naive_var)

    # Exact normalized grid-based proposal matching log_p_probe / Z_probe
    grid_vals = torch.exp(lp_q) * dz
    log_z_probe = math.log(float(grid_vals.sum().item()))
    probs_q = (grid_vals / grid_vals.sum()).detach()
    z_edges_lo = (z_q - 0.5 * dz).detach()

    def sample_p_and_logpdf(n_bulk: int):
        idx = torch.multinomial(probs_q, n_bulk, replacement=True)
        z_draw = (z_edges_lo[idx] + torch.rand(n_bulk, dtype=torch.float64) * dz).view(1, 1, n_bulk, 1)
        def eval_lp(z_in: torch.Tensor) -> torch.Tensor:
            return log_p_probe(z_in) - log_z_probe
        return z_draw, eval_lp(z_draw), eval_lp

    lam_t = torch.full((1, 1, 1, 1), lam_v, dtype=torch.float64)
    pup_t = torch.full((1, 1, 1, 1), p_up_v, dtype=torch.float64)
    ep_t = torch.full((1, 1, 1, 1), ep_v, dtype=torch.float64)
    em_t = torch.full((1, 1, 1, 1), em_v, dtype=torch.float64)

    mis_trials = []
    for _ in range(400):
        bz, lpb, fn_lp = sample_p_and_logpdf(32)
        est_mis = estimate_kou_nonlocal_mis(
            log_p_probe, x_probe, log_px, lam_t, pup_t, ep_t, em_t, bz, lpb, log_p_probe(bz), n_local=32, omega=0.5, log_bulk_proposal_fn=fn_lp
        ).squeeze()
        mis_trials.append(est_mis.numpy())

    mis_arr = np.asarray(mis_trials)
    rel_bias = np.abs(mis_arr.mean(axis=0) - true_t.numpy()) / np.maximum(np.abs(true_t.numpy()), 1.0)
    assert np.all(rel_bias < 0.08), f"Kou MIS bias too high: {rel_bias}"
    # Far-tail points x=-6.0 and x=+6.0 achieve > 50x variance reduction vs naive incoming jumps
    var_ratio = exact_naive_var_arr / np.maximum(mis_arr.var(axis=0), 1e-12)
    assert var_ratio[0] > 50.0 and var_ratio[2] > 50.0, f"Expected >50x variance reduction at tails, got {var_ratio}"


def test_asymmetric_kou_operator_invariants_and_slopes() -> None:
    set_seed(42)
    mdl = AsymmetricKouGibbsDeepONet(num_sensors=64, branch_hidden_dims=[32], trunk_hidden_dims=[32], latent_dim=16, fourier_features=8, n_quadrature=128).to(torch.float64)
    phi = _dummy_kou_phi([[-1.0, 0.15, 0.8, 0.75, 2.2, 4.2], [-0.9, 0.2, 0.0, 0.5, 3.0, 3.0]], dtype=torch.float64)
    t_eval = torch.tensor([[[1.0]], [[1.0]]], dtype=torch.float64)

    x_dense = torch.linspace(-25.0, 25.0, 1201, dtype=torch.float64).view(1, 1, -1, 1).expand(2, 1, -1, 1)
    with torch.no_grad():
        p_vals = mdl.prob(x_dense, t_eval, phi)
        assert torch.all(p_vals > 0.0)
        masses = torch.trapezoid(p_vals.squeeze(-1), x_dense.squeeze(-1), dim=-1)
        assert (masses - 1.0).abs().max().item() < 1e-4, f"Kou mass conservation error: {masses}"

        # Verify distinct asymmetric right/left exponential slopes (-2.2 on +x, -4.2 on -x)
        x_pos = torch.linspace(12.0, 20.0, 25, dtype=torch.float64).view(1, 1, -1, 1)
        x_neg = -x_pos
        lp_r = mdl.log_prob(x_pos, t_eval[:1], _dummy_kou_phi([[-1.0, 0.15, 0.8, 0.75, 2.2, 4.2]], dtype=torch.float64)).squeeze().numpy()
        lp_l = mdl.log_prob(x_neg, t_eval[:1], _dummy_kou_phi([[-1.0, 0.15, 0.8, 0.75, 2.2, 4.2]], dtype=torch.float64)).squeeze().numpy()
        slope_r, _ = np.polyfit(x_pos.squeeze().numpy(), lp_r, 1)
        slope_l, _ = np.polyfit(x_pos.squeeze().numpy(), lp_l, 1)
        assert abs(slope_r - (-2.2)) < 0.08, f"Right exponential slope mismatch: {slope_r}"
        assert abs(slope_l - (-4.2)) < 0.08, f"Left exponential slope mismatch: {slope_l}"

    # Verify float32 2nd-order backward with anomaly detection
    mdl32 = AsymmetricKouGibbsDeepONet(num_sensors=64, branch_hidden_dims=[32], trunk_hidden_dims=[32], latent_dim=16, fourier_features=8, n_quadrature=64)
    phi32 = _dummy_kou_phi([[-1.0, 0.15, 0.8, 0.75, 2.2, 4.2], [-0.9, 0.2, 0.0, 0.5, 3.0, 3.0]], dtype=torch.float32)
    xs32 = torch.linspace(-5.0, 5.0, 12, dtype=torch.float32).view(1, 1, 12, 1).expand(2, 2, 12, 1).clone().requires_grad_(True)
    ts32 = torch.tensor([[[0.4], [1.1]], [[0.4], [1.1]]], dtype=torch.float32, requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        res, _ = compute_kou_log_pide_residual(mdl32, xs32, ts32, phi32, n_local=8, n_bulk=12)
        loss = torch.nn.functional.huber_loss(res, torch.zeros_like(res), delta=4.0)
        assert torch.isfinite(loss).item()
        loss.backward()
        for p in mdl32.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()


def test_gaussian_flow_steep_weights_invertibility() -> None:
    set_seed(123)
    mdl = GaussianBaseFlowOperator(num_sensors=64, branch_hidden_dims=[32], trunk_hidden_dims=[32], latent_dim=16, n_radial=8).to(torch.float64)
    # Boost last-layer biases for radial weights to induce large sum(w) >= 4.5 (steep tanh cliffs)
    with torch.no_grad():
        mdl.ic_head[-1].bias[2 : 2 + mdl.n_radial] += 12.0
        mdl.pde_head[-1].bias[2 : 2 + mdl.n_radial] += 12.0

    phi = _dummy_phi([[0.5, 1.2, 0.2, 1.5, 0.3]], dtype=torch.float64)
    t_eval = torch.tensor([[[1.2]]], dtype=torch.float64)
    b_vec = mdl.encode_branch(phi)
    mu, sigma0, w, c, delta = mdl._flow_params(b_vec, t_eval)
    assert w.sum(dim=-1).min().item() >= 4.5

    x_test = torch.linspace(-25.0, 25.0, 501, dtype=torch.float64).view(1, 1, -1, 1).clone().requires_grad_(True)
    # Direct stress test on _invert with large w (>= 4.8) and steep slope c (>= 4.0)
    mu_s = torch.tensor([[[[0.4]]]], dtype=torch.float64)
    sig_s = torch.tensor([[[[0.7]]]], dtype=torch.float64)
    w_s = torch.full((1, 1, 1, 8), 0.65, dtype=torch.float64)  # sum(w) = 5.2
    c_s = torch.full((1, 1, 1, 8), 4.5, dtype=torch.float64)
    d_s = torch.linspace(-3.0, 3.0, 8, dtype=torch.float64).view(1, 1, 1, 8)
    xi, _ = GaussianBaseFlowOperator._invert(x_test, mu_s, sig_s, w_s, c_s, d_s)
    x_rec, _ = GaussianBaseFlowOperator._forward_transform_and_deriv(xi, mu_s, sig_s, w_s, c_s, d_s)
    assert (x_rec - x_test).abs().max().item() < 1e-10

    # End-to-end model prob + composite GL whole-space mass & finite 1st/2nd derivatives
    lp = mdl.log_prob(x_test, t_eval, phi)
    dl_dx = torch.autograd.grad(lp.sum(), x_test, create_graph=True)[0]
    d2l_dx2 = torch.autograd.grad(dl_dx.sum(), x_test)[0]
    assert torch.isfinite(lp).all() and torch.isfinite(dl_dx).all() and torch.isfinite(d2l_dx2).all()

    with torch.no_grad():
        # Verify whole-space normalization using composite Gauss-Legendre quadrature over [-250, 250]
        n_seg, gl_n = 200, 16
        gl_u, gl_w = np.polynomial.legendre.leggauss(gl_n)
        edges = np.linspace(-250.0, 250.0, n_seg + 1)
        mids = 0.5 * (edges[:-1] + edges[1:])
        halfs = 0.5 * (edges[1:] - edges[:-1])
        pts = (mids[:, None] + halfs[:, None] * gl_u[None, :]).ravel()
        wts = (halfs[:, None] * gl_w[None, :]).ravel()
        pts_t = torch.tensor(pts, dtype=torch.float64).view(1, 1, -1, 1)
        p_grid = mdl.prob(pts_t, t_eval, phi).squeeze().numpy()
        mass = float(np.sum(wts * p_grid))
        assert abs(mass - 1.0) < 1e-5, f"Steep-weight GaussianBaseFlow mass error: {mass}"


def test_cauchy_flow_and_smm_conservation_tails_and_autograd() -> None:
    set_seed(42)
    phi = _dummy_phi([[1.0, 1.0, 0.2, 1.5, 0.3], [-0.5, 1.2, 0.25, 2.0, 0.0]], dtype=torch.float64)
    t_eval = torch.tensor([[[0.75]], [[1.4]]], dtype=torch.float64)

    # Stereographic pullback quadrature over all R for heavy-tailed integrands
    from src.utils import composite_gauss_legendre_1d
    u_q, w_q, _, _ = composite_gauss_legendre_1d(
        64,
        (-1.0, -0.9998, -0.998, -0.99, -0.95, 0.0, 0.95, 0.99, 0.998, 0.9998, 1.0),
        dtype=torch.float64,
    )
    x_q = 3.0 * u_q / (1.0 - u_q * u_q)
    w_x = w_q * (3.0 * (1.0 + u_q * u_q) / ((1.0 - u_q * u_q) ** 2))
    x_grid = x_q.view(1, 1, -1, 1).expand(2, 1, -1, 1)

    for cls in (CauchyBaseFlowOperator, SMMOperator):
        mdl = cls(num_sensors=64, branch_hidden_dims=[32], trunk_hidden_dims=[32], latent_dim=16).to(torch.float64)
        with torch.no_grad():
            p_vals = mdl.prob(x_grid, t_eval, phi)
            assert torch.all(p_vals > 0.0), f"{cls.__name__} must stay strictly positive!"
            masses = (p_vals.squeeze(-1) * w_x.view(1, 1, -1)).sum(dim=-1)
            assert (masses - 1.0).abs().max().item() < 1e-4, f"{cls.__name__} whole-space mass error: {masses}"

            # Check Cauchy flow fixes asymptotic tail slope to -(1 + 1) = -2.0 regardless of alpha=1.5
            if cls is CauchyBaseFlowOperator:
                radii = torch.logspace(math.log10(30.0), math.log10(120.0), 20, dtype=torch.float64).view(1, 1, -1, 1).expand(2, 1, -1, 1)
                lp_r = mdl.log_prob(radii, t_eval, phi).squeeze().numpy()
                slope_r, _ = np.polyfit(np.log(radii[0, 0, :, 0].numpy()), lp_r[0], 1)
                assert abs(slope_r - (-2.0)) < 0.05, f"CauchyBaseFlow tail slope {slope_r} vs -2.0"

        # Verify 1st & 2nd autograd derivatives against central finite differences
        x_pr = torch.tensor([-1.1, 0.3, 1.4], dtype=torch.float64).view(1, 1, 3, 1).expand(2, 1, 3, 1).clone().requires_grad_(True)
        t_pr = t_eval.clone().requires_grad_(True)
        lp = mdl.log_prob(x_pr, t_pr, phi)
        dl_dx = torch.autograd.grad(lp.sum(), x_pr, create_graph=True)[0]
        d2l_dx2 = torch.autograd.grad(dl_dx.sum(), x_pr, create_graph=True)[0]
        dl_dt = torch.autograd.grad(lp.sum(), t_pr)[0]
        h = 1e-5
        with torch.no_grad():
            lp_xp = mdl.log_prob(x_pr.detach() + h, t_pr.detach(), phi)
            lp_xm = mdl.log_prob(x_pr.detach() - h, t_pr.detach(), phi)
            lp_x0 = mdl.log_prob(x_pr.detach(), t_pr.detach(), phi)
            fd_dx = (lp_xp - lp_xm) / (2.0 * h)
            fd_d2x = (lp_xp - 2.0 * lp_x0 + lp_xm) / (h * h)
            fd_dt = (mdl.log_prob(x_pr.detach(), t_pr.detach() + h, phi) - mdl.log_prob(x_pr.detach(), t_pr.detach() - h, phi)).sum(dim=2) / (2.0 * h)
        assert (dl_dx - fd_dx).abs().max().item() < 1e-4
        assert (d2l_dx2 - fd_d2x).abs().max().item() < 1e-3
        assert (dl_dt.sum() - fd_dt.sum()).abs().item() < 1e-4

        # Float32 anomaly-free backward through MIS Log-PIDE residual
        mdl32 = cls(num_sensors=64, branch_hidden_dims=[32], trunk_hidden_dims=[32], latent_dim=16)
        phi32 = _dummy_phi([[1.0, 1.0, 0.2, 1.5, 0.3], [-0.5, 1.2, 0.25, 2.0, 0.0]], dtype=torch.float32)
        xs32 = torch.linspace(-4.0, 4.0, 10, dtype=torch.float32).view(1, 1, 10, 1).expand(2, 1, 10, 1).clone().requires_grad_(True)
        ts32 = torch.tensor([[[0.75]], [[1.2]]], dtype=torch.float32, requires_grad=True)
        with torch.autograd.set_detect_anomaly(True):
            res, _ = compute_gauge_centered_log_pide_residual(mdl32, xs32, ts32, phi32, eps=0.05, n_local=8, n_bulk=12)
            assert torch.isfinite(res).all()
            res.pow(2).mean().backward()
            for p in mdl32.parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all()


def test_score_pinn_operator_invariants_and_autograd() -> None:
    set_seed(99)
    mdl = ScorePINNOperator(num_sensors=64, branch_hidden_dims=[32], trunk_hidden_dims=[32], latent_dim=16, n_quadrature=128).to(torch.float64)
    phi = _dummy_phi([[1.0, 1.0, 0.2, 1.5, 0.3], [0.5, 1.2, 0.25, 2.0, 0.0]], dtype=torch.float64)
    t_eval = torch.tensor([[[0.75]], [[1.4]]], dtype=torch.float64)

    from src.utils import composite_gauss_legendre_1d
    u_q, w_q, _, _ = composite_gauss_legendre_1d(
        64,
        (-1.0, -0.9998, -0.998, -0.99, -0.95, 0.0, 0.95, 0.99, 0.998, 0.9998, 1.0),
        dtype=torch.float64,
    )
    x_q = 3.0 * u_q / (1.0 - u_q * u_q)
    w_x = w_q * (3.0 * (1.0 + u_q * u_q) / ((1.0 - u_q * u_q) ** 2))
    x_grid = x_q.view(1, 1, -1, 1).expand(2, 1, -1, 1)

    with torch.no_grad():
        p_vals = mdl.prob(x_grid, t_eval, phi)
        assert torch.all(p_vals >= 0.0)
        x_core = torch.linspace(-5.0, 5.0, 51, dtype=torch.float64).view(1, 1, -1, 1).expand(2, 1, -1, 1)
        assert torch.all(mdl.prob(x_core, t_eval, phi) > 0.0)
        masses = (p_vals.squeeze(-1) * w_x.view(1, 1, -1)).sum(dim=-1)
        assert (masses - 1.0).abs().max().item() < 1e-5, f"ScorePINNOperator whole-space mass error: {masses}"

    # Verify float32 2nd-order backward through Log-PIDE residual
    mdl32 = ScorePINNOperator(num_sensors=64, branch_hidden_dims=[32], trunk_hidden_dims=[32], latent_dim=16, n_quadrature=64)
    phi32 = _dummy_phi([[1.0, 1.0, 0.2, 1.5, 0.3], [0.5, 1.2, 0.25, 2.0, 0.0]], dtype=torch.float32)
    xs32 = torch.linspace(-4.0, 4.0, 10, dtype=torch.float32).view(1, 1, 10, 1).expand(2, 1, 10, 1).clone().requires_grad_(True)
    ts32 = torch.tensor([[[0.75]], [[1.2]]], dtype=torch.float32, requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        res, _ = compute_gauge_centered_log_pide_residual(mdl32, xs32, ts32, phi32, eps=0.05, n_local=8, n_bulk=12)
        assert torch.isfinite(res).all()
        res.pow(2).mean().backward()
        for p in mdl32.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()


def test_adaptive_t_flow_operator_invariants_and_autograd() -> None:
    set_seed(77)
    mdl = AdaptiveStudentTFlowOperator(num_sensors=64, branch_hidden_dims=[32], trunk_hidden_dims=[32], latent_dim=16, n_radial=8).to(torch.float64)
    phi = _dummy_phi([[1.0, 1.0, 0.2, 1.5, 0.3], [-0.5, 1.2, 0.25, 2.0, 0.0]], dtype=torch.float64)
    t_eval = torch.tensor([[[0.75]], [[1.4]]], dtype=torch.float64)

    from src.utils import composite_gauss_legendre_1d
    u_q, w_q, _, _ = composite_gauss_legendre_1d(
        64,
        (-1.0, -0.9998, -0.998, -0.99, -0.95, 0.0, 0.95, 0.99, 0.998, 0.9998, 1.0),
        dtype=torch.float64,
    )
    x_q = 3.0 * u_q / (1.0 - u_q * u_q)
    w_x = w_q * (3.0 * (1.0 + u_q * u_q) / ((1.0 - u_q * u_q) ** 2))
    x_grid = x_q.view(1, 1, -1, 1).expand(2, 1, -1, 1)

    with torch.no_grad():
        p_vals = mdl.prob(x_grid, t_eval, phi)
        assert torch.all(p_vals > 0.0)
        masses = (p_vals.squeeze(-1) * w_x.view(1, 1, -1)).sum(dim=-1)
        assert (masses - 1.0).abs().max().item() < 1e-4, f"AdaptiveStudentTFlow mass error: {masses}"

    mdl32 = AdaptiveStudentTFlowOperator(num_sensors=64, branch_hidden_dims=[32], trunk_hidden_dims=[32], latent_dim=16, n_radial=8)
    phi32 = _dummy_phi([[1.0, 1.0, 0.2, 1.5, 0.3], [-0.5, 1.2, 0.25, 2.0, 0.0]], dtype=torch.float32)
    xs32 = torch.linspace(-4.0, 4.0, 10, dtype=torch.float32).view(1, 1, 10, 1).expand(2, 1, 10, 1).clone().requires_grad_(True)
    ts32 = torch.tensor([[[0.75]], [[1.2]]], dtype=torch.float32, requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        res, _ = compute_gauge_centered_log_pide_residual(mdl32, xs32, ts32, phi32, eps=0.05, n_local=8, n_bulk=12)
        assert torch.isfinite(res).all()
        res.pow(2).mean().backward()
        for p in mdl32.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()


def test_levy_score_pinn_operator_invariants_and_autograd() -> None:
    set_seed(101)
    mdl = LevyScorePINNOperator(num_sensors=64, branch_hidden_dims=[32], trunk_hidden_dims=[32], latent_dim=16, n_quadrature=128).to(torch.float64)
    phi = _dummy_phi([[1.0, 1.0, 0.2, 1.5, 0.3], [-0.5, 1.2, 0.25, 2.0, 0.0]], dtype=torch.float64)
    t_eval = torch.tensor([[[0.75]], [[1.4]]], dtype=torch.float64)

    from src.utils import composite_gauss_legendre_1d
    u_q, w_q, _, _ = composite_gauss_legendre_1d(
        64,
        (-1.0, -0.9998, -0.998, -0.99, -0.95, -0.80, 0.0, 0.80, 0.95, 0.99, 0.998, 0.9998, 1.0),
        dtype=torch.float64,
    )
    x_q = 3.0 * u_q / (1.0 - u_q * u_q)
    w_x = w_q * (3.0 * (1.0 + u_q * u_q) / ((1.0 - u_q * u_q) ** 2))
    x_grid = x_q.view(1, 1, -1, 1).expand(2, 1, -1, 1)

    with torch.no_grad():
        p_vals = mdl.prob(x_grid, t_eval, phi)
        assert torch.all(p_vals >= 0.0)
        x_core = torch.linspace(-5.0, 5.0, 51, dtype=torch.float64).view(1, 1, -1, 1).expand(2, 1, -1, 1)
        assert torch.all(mdl.prob(x_core, t_eval, phi) > 0.0)
        masses = (p_vals.squeeze(-1) * w_x.view(1, 1, -1)).sum(dim=-1)
        assert (masses - 1.0).abs().max().item() < 1e-6, f"LevyScorePINNOperator mass error: {masses}"

    mdl32 = LevyScorePINNOperator(num_sensors=64, branch_hidden_dims=[32], trunk_hidden_dims=[32], latent_dim=16, n_quadrature=64)
    phi32 = _dummy_phi([[1.0, 1.0, 0.2, 1.5, 0.3], [-0.5, 1.2, 0.25, 2.0, 0.0]], dtype=torch.float32)
    xs32 = torch.linspace(-4.0, 4.0, 10, dtype=torch.float32).view(1, 1, 10, 1).expand(2, 1, 10, 1).clone().requires_grad_(True)
    ts32 = torch.tensor([[[0.75]], [[1.2]]], dtype=torch.float32, requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        res, _ = compute_gauge_centered_log_pide_residual(mdl32, xs32, ts32, phi32, eps=0.05, n_local=8, n_bulk=12)
        assert torch.isfinite(res).all()
        res.pow(2).mean().backward()
        for p in mdl32.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
