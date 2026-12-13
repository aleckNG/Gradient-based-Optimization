# Gradient-Based Optimization Algorithms in Machine Learning

From-scratch **NumPy** implementation, theoretical verification, and reproducible empirical benchmarking of classical first-order and adaptive gradient-based optimization algorithms.

## Overview

This repository provides a modular, dependency-light optimization framework built without high-level autograd optimizers (`torch.optim`) to isolate and study update mechanics, numerical stability, and convergence behavior across ill-conditioned and high-dimensional sparse problems.

### Key Highlights

* **9 Optimizers Implemented from Scratch (`optim/`)**:

  * **First-Order Methods (Part Đ)**: Gradient Descent (GD), Stochastic Gradient Descent (SGD), Heavy-Ball Momentum, and Nesterov Accelerated Gradient (NAG).

  * **Adaptive Methods (Part N)**: AdaGrad, RMSProp, Adam, AMSGrad, and AdamW.

  * **Learning Rate Schedulers**: `ConstantLR`, `StepDecayLR`, `InverseSqrtLR`, and `StronglyConvexDecayLR`.

* **Rigorous Verification (`tests/`)**: Validated against central finite-difference gradient checks (relative error $< 10^{-6}$) and numerical cross-validation against PyTorch (`atol = 1e-6`).

* **Three-Tier Problem Hierarchy (`problems/`)**: Analytical quadratic functions with controllable condition number $\kappa$, $L_2$-regularized logistic regression on LIBSVM sparse datasets (`w8a`, `a9a`), and MLP models.

* **Reproducible Experiment Pipeline (`experiments/`, `results/`)**: 532 standardized JSON execution logs capturing hyperparameters, random seeds, git commit hashes, library versions, and 300-DPI publication figures (`figures/`).

## Mathematical Formulation

Given objective $f(x)$ with gradient $g_{t} = \nabla f(x_{t-1})$, step index $t \ge 1$, and learning rate $\eta$:

| Optimizer | Update Rule | Implementation Notes | 
| ----- | ----- | ----- | 
| **GD / SGD** | $x_{t} = x_{t-1} - \eta g_{t}$ | Stateless full-batch or mini-batch update | 
| **Momentum** | $\begin{aligned} v_{t} &= \beta v_{t-1} + g_{t} \\ x_{t} &= x_{t-1} - \eta v_{t} \end{aligned}$ | Heavy-ball velocity buffer ($\beta = 0.9$) | 
| **Nesterov (NAG)** | $\begin{aligned} v_{t} &= \beta v_{t-1} + g_{t} \\ x_{t} &= x_{t-1} - \eta (g_{t} + \beta v_{t}) \end{aligned}$ | Lookahead momentum formulation | 
| **AdaGrad** | $\begin{aligned} s_{t} &= s_{t-1} + g_{t} \odot g_{t} \\ x_{t} &= x_{t-1} - \frac{\eta}{\sqrt{s_{t}} + \varepsilon} \odot g_{t} \end{aligned}$ | Hadamard square `g ** 2`; $\varepsilon = 10^{-10}$ strictly outside $\sqrt{\cdot}$ | 
| **RMSProp** | $\begin{aligned} v_{t} &= \rho v_{t-1} + (1 - \rho)(g_{t} \odot g_{t}) \\ x_{t} &= x_{t-1} - \frac{\eta}{\sqrt{v_{t}} + \varepsilon} \odot g_{t} \end{aligned}$ | Exponential moving average ($\rho = 0.9$, $\varepsilon = 10^{-8}$) | 
| **Adam** | $\begin{aligned} m_{t} &= \beta_{1} m_{t-1} + (1 - \beta_{1}) g_{t} \\ v_{t} &= \beta_{2} v_{t-1} + (1 - \beta_{2})(g_{t} \odot g_{t}) \\ \hat{m}_{t} &= \frac{m_{t}}{1 - \beta_{1}^{t}}, \quad \hat{v}_{t} = \frac{v_{t}}{1 - \beta_{2}^{t}} \\ x_{t} &= x_{t-1} - \frac{\eta}{\sqrt{\hat{v}_{t}} + \varepsilon} \odot \hat{m}_{t} \end{aligned}$ | Bias-corrected 1st & 2nd moments ($\beta_{1} = 0.9, \beta_{2} = 0.999$) | 
| **AMSGrad** | $\begin{aligned} \hat{v}_{t}^{\max} &= \max(\hat{v}_{t-1}^{\max}, v_{t}) \\ x_{t} &= x_{t-1} - \frac{\eta}{\sqrt{\hat{v}_{t}^{\max}} + \varepsilon} \odot \hat{m}_{t} \end{aligned}$ | Non-decreasing second-moment denominator | 
| **AdamW** | $x_{t} = (1 - \eta \lambda_{\text{wd}}) x_{t-1} - \frac{\eta}{\sqrt{\hat{v}_{t}} + \varepsilon} \odot \hat{m}_{t}$ | Decoupled weight decay applied prior to adaptive step | 

## Repository Structure

```
Gradient-based-Optimization/
├── data/
│   └── download_data.py              # Auto-downloader for LIBSVM sparse datasets (w8a, a9a)
├── docs/
│   ├── detailed_project_report.md    # End-to-end technical summary & compliance matrix
│   ├── exp04_adagrad_report.md       # Deep-dive analysis of AdaGrad effective-LR decay
│   ├── report_part_n.md              # Adaptive optimization report (Part N)
│   └── theory_proofs.md              # Bias correction derivation, AdamW analysis & Q&A
├── experiments/
│   ├── exp04_adagrad_decay.py        # Exp 4: AdaGrad decay vs. RMSProp stabilization
│   ├── exp05_adam_bias_correction.py # Exp 5: Impact of Adam bias correction in early steps
│   ├── exp06_fair_tuning.py          # Exp 6: 13-LR log-grid sensitivity benchmark (5 seeds)
│   └── exp07_adam_counterexample.py  # Exp 7: Reddi et al. (2018) counterexample & AMSGrad
├── figures/
│   ├── fig04_adagrad_decay.png       # Effective LR decay & sub-optimality gap curves
│   ├── fig05_bias_correction.png     # Early step norms & convergence lag comparison
│   ├── fig06_lr_sensitivity.png      # Learning rate sensitivity curves with min-max bands
│   └── fig07_adam_counterexample.png # Online 1D trajectories & β₂ sweep analysis
├── optim/
│   ├── __init__.py
│   ├── base.py                       # Abstract Optimizer interface & unified run() engine
│   ├── first_order.py                # GD, SGD, Momentum, Nesterov
│   ├── adaptive.py                   # AdaGrad, RMSProp, Adam, AMSGrad, AdamW
│   └── schedules.py                  # Learning rate decay schedules
├── problems/
│   ├── quadratic.py                  # Tier 1: Least-squares quadratic with tunable κ
│   ├── logistic.py                   # Tier 2: L2-regularized logistic regression (dense & CSR)
│   └── mlp.py                        # Tier 3: Multi-Layer Perceptron
├── results/                          # 532 raw JSON experiment logs with full metadata
├── tests/
│   ├── test_logistic_gradcheck.py    # Central finite-difference gradient verification
│   └── test_vs_pytorch.py            # Numerical equivalence tests against torch.optim
├── utils/
│   └── logger.py                     # Standardized JSON logger (git hash, versions, seeds)
├── DATA.md                           # Dataset statistics & preprocessing documentation
├── adagrad_test.py                   # Standalone sparse logistic regression demo
├── requirements.txt                  # Python package dependencies
├── run_all.sh                        # Master script for tests, data setup, and experiments
└── README.md

```

## Problem Hierarchy & Datasets

1. **Tier 1 — Analytical Quadratic (`problems/quadratic.py`)**:
   

   $$
   f(x) = \frac{1}{2n}\Vert{}Ax - b\Vert{}_{2}^{2}, \qquad \nabla f(x) = \frac{1}{n}A^{\top}(Ax - b)
   $$

   
   Constructed with log-spaced eigenvalues in $[\mu, L]$ to control the condition number $\kappa = L / \mu$ and verify theoretical stability thresholds ($\eta < 2/L$) and conditioning rates.

2. **Tier 2 —** $L_{2}$**-Regularized Logistic Regression (`problems/logistic.py`)**:
   

   $$
   f(w) = \frac{1}{n}\sum_{i=1}^{n} \log\left(1 + \exp(-y_{i} x_{i}^{\top} w)\right) + \frac{\lambda}{2}\Vert{}w\Vert{}_{2}^{2}, \qquad y_{i} \in \{-1, +1\}
   $$

   * **Primary Dataset (`w8a`)**: $49,749$ samples $\times$ $300$ features (\~$96.1\%$ sparsity, \~11.6 non-zeros/sample), stored as `scipy.sparse.csr_matrix` for $O(\text{nnz})$ matrix-vector products.

   * **Secondary Dataset (`a9a`)**: $32,561$ samples $\times$ $123$ features.

   * **Theoretical Constants & Reference Optimum**: Smoothness bound $L = \frac{\lambda_{\max}(X^{\top} X)}{4n} + \lambda$ computed via `scipy.sparse.linalg.svds`; reference optimum $f^{*}$ computed via SciPy `L-BFGS-B` (`gtol=1e-12`, `ftol=1e-18`).

3. **Tier 3 — Neural Networks (`problems/mlp.py`)**: Optional non-convex extension.

## Getting Started

### 1. Installation

```
git clone https://github.com/aleckNG/Gradient-based-Optimization.git
cd Gradient-based-Optimization
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

```

### 2. Run Verification Tests

Verify analytical gradients against finite differences and confirm numerical agreement (`atol=1e-6`) with PyTorch:

```
pytest tests/ -v

```

### 3. Download Benchmark Datasets

Download and decompress LIBSVM sparse datasets (`w8a`, `a9a`) into `data/`:

```
python data/download_data.py

```

### 4. Reproduce All Experiments

Execute the full test suite, dataset check, and all adaptive optimization experiments sequentially:

```
bash run_all.sh

```

Or run individual experiments directly:

```
python experiments/exp04_adagrad_decay.py
python experiments/exp05_adam_bias_correction.py
python experiments/exp06_fair_tuning.py
python experiments/exp07_adam_counterexample.py

```
