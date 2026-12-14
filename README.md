# SP-Levy-DeepONet

**Tail-Matched Structure-Preserving Neural Operators for Lévy–Fokker–Planck Equations**

Huy Hoang Le, Kim-Anh Nguyen, and Guang Lin

---

## Overview

`sp_levy_deeponet` provides structure-preserving neural operator architectures, variance-controlled nonlocal PIDE training losses, and rare-event importance-sampling estimators for solving parametric Fokker–Planck and Lévy–Fokker–Planck partial integro-differential equations (PIDEs) on unbounded $\mathbb{R}^d$:

- **Architecture A (`SP-Levy-DeepONet`, $d \le 3$):** Whole-space stereographic compactification paired with analytical Chechkin–Klafter–Metzler (CKM) or asymmetric Kou tail envelopes and nonsingular Gauss–Legendre / polar quadrature normalization over the unit ball $B_1(0)$.
- **Architecture B (`SP-Levy-Flow`, $d \ge 4$):** $\alpha$-conditioned mixture-base coupling flows pushing forward an index-matched Gaussian–Student-$t$ base distribution through center-localized reversible coupling layers with exact analytical normalization ($\log Z \equiv 0$).
- **Gauge-Invariant Logarithmic Residuals:** Mean-centered time derivatives $\partial_t \tilde{s} - \mathbb{E}_{\hat{p}}[\partial_t \tilde{s}]$ eliminate normalization-drift gauge bias during physics-informed training.
- **Dual-Defensive Multiple Importance Sampling (MIS):** Small-jump effective diffusivity decomposition combined with a two-channel balance-heuristic MIS estimator that bounds relative jump-estimation variance uniformly across space.
- **Zero-Retraining Downstream Inference:** Frozen operators support forward density evaluation, differentiable maximum-a-posteriori parameter calibration, directional cone and quadratic limit-state rare-event estimation, and exact autodiff risk sensitivities.

---

## Repository Structure

```text
├── configs/
│   └── default.yaml                 # Default training, quadrature, and benchmark settings
├── src/
│   ├── __init__.py
│   ├── compactification.py          # Stereographic compactification, CKM & Kou tail envelopes
│   ├── coupling_flow.py             # Architecture B index-matched Student-t mixture coupling flows
│   ├── models.py                    # 1D Architecture A (SP-Levy-DeepONet)
│   ├── models_2d.py                 # 2D polar-quadrature SP-Levy-DeepONet
│   ├── levy_quadrature.py           # Small-jump Deff split & Dual-Defensive MIS quadrature
│   ├── kou_quadrature.py            # Asymmetric Kou jump operator & twin-replicate estimators
│   ├── losses.py                    # Gauge-centered log-PIDE & Huber/twin losses
│   ├── baselines.py                 # Baseline surrogates (flows, mixtures, score & soft-penalty)
│   ├── metrics.py                   # Mass violation, TV, KL, W1, SW1, CF-RMSE, tail metrics
│   ├── reference_solvers.py         # Fourier, Crank-Nicolson, and Kanter Monte Carlo solvers
│   └── utils.py                     # Seeding, logging, and YAML configuration helpers
├── experiments/                     # Reproducible benchmark, ablation, and audit scripts
├── tests/                           # Unit tests for invariants, Theorem 1, Kou, and 4D/6D flows
└── pyproject.toml                   # Package metadata and dependencies
```

---

## Installation

Requires Python `>= 3.10` and PyTorch `>= 2.1.0`.

```bash
git clone https://github.com/HuyHoangLe0201/SP-Levy-DeepONet.git
cd SP-Levy-DeepONet
pip install -e ".[dev]"
```

---

## Quick Verification

Run the unit test suite to verify probabilistic admissibility invariants, gauge invariance, Theorem 1 MIS variance bounds, asymmetric Kou operators, and high-dimensional coupling flows:

```bash
python -m pytest -q
```

---

## Reproducing Experiments

All experiment scripts read hyperparameters from `configs/default.yaml` (or internal reproducible schedules) and write outputs under `results/`:

- **Theorem 1 variance scaling & phase diagram:**
  ```bash
  python experiments/verify_theorem1.py
  python experiments/run_theorem1_nmin_scaling.py
  ```
- **1D $\alpha$-stable Ornstein–Uhlenbeck benchmark & generalization:**
  ```bash
  python experiments/run_benchmark0_ou.py
  ```
- **1D bistable Duffing oscillator & baseline comparisons:**
  ```bash
  python experiments/run_benchmark1_duffing.py
  python experiments/run_milestone2_duffing_baselines.py
  ```
- **1D asymmetric Kou jump-diffusion:**
  ```bash
  python experiments/run_benchmark2_kou.py
  ```
- **4D / 6D coupled oscillators & inverse parameter calibration:**
  ```bash
  python experiments/run_benchmark3_highdim_and_inverse.py
  python experiments/run_revision_multidim.py
  ```
- **Directional rare-event estimation, anisotropic limit states & sensitivities:**
  ```bash
  python experiments/run_rare_event_generation.py
  python experiments/run_directional_reliability_audit.py
  python experiments/run_star_shaped_and_sensitivity_audit.py
  ```
- **Controlled ablation studies:**
  ```bash
  python experiments/run_ablations.py
  ```

---

## Citation

If you use this codebase in your research, please cite:

```bibtex
@article{le2026splevy,
  title   = {Tail-Matched Structure-Preserving Neural Operators for L\'evy--Fokker--Planck Equations},
  author  = {Le, Huy Hoang and Nguyen, Kim-Anh and Lin, Guang},
  journal = {Submitted to Journal of Computational Physics},
  year    = {2026}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
