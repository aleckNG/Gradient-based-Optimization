[repository_readme (2).md](https://github.com/user-attachments/files/36278279/repository_readme.2.md)
# Gradient-Based Optimization Algorithms in Machine Learning

From-scratch **NumPy** implementation, theoretical verification, and reproducible empirical benchmarking of classical first-order and adaptive gradient-based optimization algorithms.

---

## Overview

This repository provides a modular, dependency-light optimization framework built without high-level autograd optimizers (`torch.optim`) to isolate and study update mechanics, numerical stability, and convergence behavior across ill-conditioned and high-dimensional sparse problems.

### Key Highlights
- **9 Optimizers Implemented from Scratch (`optim/`)**:
  - **First-Order Methods (Part Đ)**: Gradient Descent (GD), Stochastic Gradient Descent (SGD), Heavy-Ball Momentum, and Nesterov Accelerated Gradient (NAG).
  - **Adaptive Methods (Part N)**: AdaGrad, RMSProp, Adam, AMSGrad, and AdamW.
  - **Learning Rate Schedulers**: `ConstantLR`, `StepDecayLR`, `InverseSqrtLR`, and `StronglyConvexDecayLR`.
- **Rigorous Verification (`tests/`)**: Validated against central finite-difference gradient checks (relative error $< 10^{-6}$) and numerical cross-validation against PyTorch (`atol = 1e-6`).
- **Three-Tier Problem Hierarchy (`problems/`)**: Analytical quadratic functions with controllable condition number $\kappa$, $L_2$-regularized logistic regression on LIBSVM sparse datasets (`w8a`, `a9a`), and MLP models.
- **Reproducible Experiment Pipeline (`experiments/`, `results/`)**: 532 standardized JSON execution logs capturing hyperparameters, random seeds, git commit hashes, library versions, and 300-DPI publication figures (`figures/`).

---

## Mathematical Formulation

Given objective $f(x)$ with gradient $g_t = \nabla f(x_{t-1})$, step index $t \ge 1$, and learning rate $\eta$:

| Optimizer | Key Hyperparameters | Implementation Notes |
| :--- | :--- | :--- |
| **GD / SGD** | $\eta$ | Stateless full-batch or mini-batch update |
| **Momentum** | $\eta, \; \beta = 0.9$ | Heavy-ball velocity buffer |
| **Nesterov (NAG)** | $\eta, \; \beta = 0.9$ | Lookahead momentum formulation |
| **AdaGrad** | $\eta, \; \varepsilon = 10^{-10}$ | Hadamard square `g ** 2`; $\varepsilon$ strictly outside $\sqrt{\cdot}$ |
| **RMSProp** | $\eta, \; \rho = 0.9, \; \varepsilon = 10^{-8}$ | Exponential moving average of squared gradients |
| **Adam** | $\eta, \; \beta_1 = 0.9, \; \beta_2 = 0.999, \; \varepsilon = 10^{-8}$ | Bias-corrected 1st & 2nd moments |
| **AMSGrad** | $\eta, \; \beta_1 = 0.9, \; \beta_2 = 0.999, \; \varepsilon = 10^{-8}$ | Non-decreasing second-moment denominator |
| **AdamW** | $\eta, \; \lambda_{\text{wd}}, \; \beta_1 = 0.9, \; \beta_2 = 0.999$ | Decoupled weight decay applied prior to adaptive step |

### Update Rules

- **GD / SGD**
$$
x_t = x_{t-1} - \eta g_t
$$

- **Momentum**
$$
\begin{aligned}
v_t &= \beta v_{t-1} + g_t \\
x_t &= x_{t-1} - \eta v_t
\end{aligned}
$$

- **Nesterov (NAG)**
$$
\begin{aligned}
v_t &= \beta v_{t-1} + g_t \\
x_t &= x_{t-1} - \eta (g_t + \beta v_t)
\end{aligned}
$$

- **AdaGrad**
$$
\begin{aligned}
s_t &= s_{t-1} + g_t \odot g_t \\
x_t &= x_{t-1} - \frac{\eta}{\sqrt{s_t} + \varepsilon} \odot g_t
\end{aligned}
$$

- **RMSProp**
$$
\begin{aligned}
v_t &= \rho v_{t-1} + (1 - \rho)(g_t \odot g_t) \\
x_t &= x_{t-1} - \frac{\eta}{\sqrt{v_t} + \varepsilon} \odot g_t
\end{aligned}
$$

- **Adam**
$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1 - \beta_1) g_t \\
v_t &= \beta_2 v_{t-1} + (1 - \beta_2)(g_t \odot g_t) \\
\hat{m}_t &= \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t} \\
x_t &= x_{t-1} - \frac{\eta}{\sqrt{\hat{v}_t} + \varepsilon} \odot \hat{m}_t
\end{aligned}
$$

- **AMSGrad**
$$
\begin{aligned}
\hat{v}_t^{\max} &= \max(\hat{v}_{t-1}^{\max}, v_t) \\
x_t &= x_{t-1} - \frac{\eta}{\sqrt{\hat{v}_t^{\max}} + \varepsilon} \odot \hat{m}_t
\end{aligned}
$$

- **AdamW**
$$
x_t = (1 - \eta \lambda_{\text{wd}}) x_{t-1} - \frac{\eta}{\sqrt{\hat{v}_t} + \varepsilon} \odot \hat{m}_t
$$
---

## Repository Structure

```text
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

---

## Problem Hierarchy & Datasets

1. **Tier 1 — Analytical Quadratic (`problems/quadratic.py`)**:
   $$f(x) = \frac{1}{2n}\|Ax - b\|_{2}^{2}, \qquad \nabla f(x) = \frac{1}{n}A^{\top}(Ax - b)$$
   Constructed with log-spaced eigenvalues in $[\mu, L]$ to control the condition number $\kappa = L / \mu$ and verify theoretical stability thresholds ($\eta < 2/L$) and conditioning rates.
2. **Tier 2 — $L_{2}$-Regularized Logistic Regression (`problems/logistic.py`)**:
   $$f(w) = \frac{1}{n}\sum_{i=1}^{n} \log\left(1 + \exp(-y_{i} x_{i}^{\top} w)\right) + \frac{\lambda}{2}\|w\|_{2}^{2}, \qquad y_{i} \in \{-1, +1\}$$
   - **Primary Dataset (`w8a`)**: $49,749$ samples $\times$ $300$ features (~$96.1\%$ sparsity, ~11.6 non-zeros/sample), stored as `scipy.sparse.csr_matrix` for $O(\text{nnz})$ matrix-vector products.
   - **Secondary Dataset (`a9a`)**: $32,561$ samples $\times$ $123$ features.
   - **Theoretical Constants & Reference Optimum**: Smoothness bound $L = \frac{\lambda_{\max}(X^{\top} X)}{4n} + \lambda$ computed via `scipy.sparse.linalg.svds`; reference optimum $f^{*}$ computed via SciPy `L-BFGS-B` (`gtol=1e-12`, `ftol=1e-18`).
3. **Tier 3 — Neural Networks (`problems/mlp.py`)**: Optional non-convex extension.

---

## Getting Started

### 1. Installation

```bash
git clone https://github.com/aleckNG/Gradient-based-Optimization.git
cd Gradient-based-Optimization
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Verification Tests

Verify analytical gradients against finite differences and confirm numerical agreement (`atol=1e-6`) with PyTorch:

```bash
pytest tests/ -v
```

### 3. Download Benchmark Datasets

Download and decompress LIBSVM sparse datasets (`w8a`, `a9a`) into `data/`:

```bash
python data/download_data.py
```

### 4. Reproduce All Experiments

Execute the full test suite, dataset check, and all adaptive optimization experiments sequentially:

```bash
bash run_all.sh
```

Or run individual experiments directly:

```bash
python experiments/exp04_adagrad_decay.py
python experiments/exp05_adam_bias_correction.py
python experiments/exp06_fair_tuning.py
python experiments/exp07_adam_counterexample.py
```

---

## Experiments & Key Findings

| Exp | Script & Figure | Research Question & Core Empirical Finding |
| :--- | :--- | :--- |
| **Exp 4** | `exp04_adagrad_decay.py`<br>`fig04_adagrad_decay.png` | **AdaGrad Decay vs. RMSProp**: On `w8a` ($n=5,000, \eta=0.05$, 400 steps), AdaGrad's cumulative squared gradient causes active-coordinate step sizes to decay as $O(1/\sqrt{t})$, slowing progress ($f(x_{400}) - f^{*} = 5.50 \times 10^{-3}$). RMSProp's EMA ($\rho=0.9$) stabilizes effective step sizes and reaches $3.40 \times 10^{-3}$ by step ~75. |
| **Exp 5** | `exp05_adam_bias_correction.py`<br>`fig05_bias_correction.png` | **Adam Bias Correction**: Zero initialization biases raw moments by $\mathbb{E}[m_{t}] = (1 - \beta_{1}^{t})\mathbb{E}[g]$. Removing bias correction shrinks initial step norms by ~70% and causes a visible convergence lag during the first ~40 iterations. |
| **Exp 6** | `exp06_fair_tuning.py`<br>`fig06_lr_sensitivity.png` | **Fair Tuning & LR Sensitivity**: Sweeping 13 log-spaced learning rates $\eta \in [10^{-5}, 1.0]$ across 5 seeds (`batch_size=128`, 200 steps) shows **Adam** achieves a median loss of `0.385` over a **~2-decade wide basin** ($3.2 \times 10^{-3}$ to $5.6 \times 10^{-2}$), whereas SGD (`0.404`) has a narrow basin and diverges for $\eta \ge 0.38$. |
| **Exp 7** | `exp07_adam_counterexample.py`<br>`fig07_adam_counterexample.png` | **Adam Non-Convergence & AMSGrad**: On the Reddi et al. (2018) 1D online problem ($C=3, x^{*}=-1$), small $\beta_{2} \le 0.2$ (including critical $\beta_{2} = 0.1$) causes Adam to drift to the worst boundary ($x_{T} = +0.995$). **AMSGrad** preserves $\hat{v}_{t}^{\max}$ and converges to $x^{*} = -1.000$. At default $\beta_{2} = 0.999$, both converge cleanly. |

---

## Contributors

- **Nguyễn Kiên Đức** ([@aleckNG](https://github.com/aleckNG)) — First-Order Optimization Methods (Part Đ), Tier 1 Quadratic Problems, Conditioning & Trajectory Analysis.
- **Nguyễn Đình Nam** (`2412172`) — Adaptive Optimization Methods (Part N), Tier 2 Sparse Logistic Regression (`w8a`), Fair LR Tuning Infrastructure, PyTorch Validation & JSON Logging.
- **Course**: *Cài đặt, khảo sát và so sánh thực nghiệm các thuật toán tối ưu dựa trên gradient trong học máy* — Ho Chi Minh City University of Technology (HCMUT - VNU-HCM).
