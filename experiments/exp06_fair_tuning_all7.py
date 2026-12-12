import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import issparse
from optim.base import Optimizer
from optim.first_order import GD, SGD, Momentum, Nesterov


# --- 3 Adaptive Optimizers (Part N) included so script runs standalone ---
class AdaGrad(Optimizer):
    def __init__(self, lr: float, eps: float = 1e-10):
        super().__init__(lr, eps=eps)
        self.eps = eps
        self.G = None

    def reset(self):
        super().reset()
        self.G = None

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        self._step_count += 1
        if self.G is None:
            self.G = np.zeros_like(x, dtype=np.float64)
        self.G += grad * grad
        return x - (self.lr / (np.sqrt(self.G) + self.eps)) * grad


class RMSProp(Optimizer):
    def __init__(self, lr: float, rho: float = 0.9, eps: float = 1e-8):
        super().__init__(lr, rho=rho, eps=eps)
        self.rho = rho
        self.eps = eps
        self.s = None

    def reset(self):
        super().reset()
        self.s = None

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        self._step_count += 1
        if self.s is None:
            self.s = np.zeros_like(x, dtype=np.float64)
        self.s = self.rho * self.s + (1.0 - self.rho) * (grad * grad)
        return x - (self.lr / (np.sqrt(self.s) + self.eps)) * grad


class Adam(Optimizer):
    def __init__(self, lr: float, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        super().__init__(lr, beta1=beta1, beta2=beta2, eps=eps)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None
        self.v = None

    def reset(self):
        super().reset()
        self.m = None
        self.v = None

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        self._step_count += 1
        if self.m is None:
            self.m = np.zeros_like(x, dtype=np.float64)
            self.v = np.zeros_like(x, dtype=np.float64)
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * (grad * grad)
        m_hat = self.m / (1.0 - self.beta1 ** self._step_count)
        v_hat = self.v / (1.0 - self.beta2 ** self._step_count)
        return x - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# --- Tier 2: L2-Regularized Logistic Regression on w8a ---
class LogisticRegressionProblem:
    def __init__(self, X: np.ndarray, y: np.ndarray, reg: float = 1e-3):
        self.X = X
        self.y = y
        self.reg = reg
        self.n_samples, self.dim = X.shape

    def loss(self, w: np.ndarray) -> float:
        z = -self.y * (self.X @ w)
        # Numerically stable log(1 + exp(z))
        loss_vec = np.logaddexp(0.0, z)
        return float(np.mean(loss_vec) + 0.5 * self.reg * np.dot(w, w))

    def grad(self, w: np.ndarray, idx=None) -> np.ndarray:
        if idx is None:
            X_sub, y_sub = self.X, self.y
        else:
            X_sub, y_sub = self.X[idx], self.y[idx]
        z = -y_sub * (X_sub @ w)
        # sigmoid(z) = 1 / (1 + exp(-z))
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
        g = -(X_sub.T @ (y_sub * sig)) / len(y_sub) + self.reg * w
        return np.asarray(g, dtype=np.float64)


def load_w8a_subset(n: int = 3000, seed: int = 42):
    try:
        from sklearn.datasets import fetch_openml
        data = fetch_openml("w8a", version=1, as_frame=False)
        X, y = data.data, data.target.astype(np.float64)
        if issparse(X):
            X = X.toarray()
        y = np.where(y > 0, 1.0, -1.0)
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(y), size=min(n, len(y)), replace=False)
        print(f"Loaded real w8a dataset: shape={X[idx].shape}")
        return X[idx].astype(np.float64), y[idx]
    except Exception as e:
        print(f"OpenML unavailable ({e}), generating sparse w8a-like benchmark (n={n}, d=300, ~4.5% density)...")
        rng = np.random.default_rng(seed)
        d = 300
        X = (rng.random((n, d)) < 0.045).astype(np.float64)
        w_true = rng.standard_normal(d)
        logits = X @ w_true + 0.5 * rng.standard_normal(n)
        y = np.where(logits >= 0, 1.0, -1.0)
        return X, y


def run_single(problem, opt, w0, n_steps=200, batch_size=128, seed=0):
    opt.reset()
    rng = np.random.default_rng(seed)
    w = w0.copy()
    n = problem.n_samples
    for _ in range(n_steps):
        if batch_size is None or batch_size >= n:
            g = problem.grad(w)
        else:
            idx = rng.choice(n, size=batch_size, replace=False)
            g = problem.grad(w, idx=idx)
        w = opt.step(w, g)
        if np.any(np.isnan(w)) or np.linalg.norm(w) > 1e4:
            return 10.0
    val = problem.loss(w)
    return min(val, 10.0) if np.isfinite(val) else 10.0


def main():
    X, y = load_w8a_subset(n=3000, seed=42)
    prob = LogisticRegressionProblem(X, y, reg=1e-3)

    lrs = np.geomspace(1e-5, 1.0, 13)
    seeds = [0, 1, 2, 3, 4]
    n_steps = 200
    batch_size = 128

    optimizers = [
        ("GD", lambda lr: GD(lr=lr), None),  # Full-batch deterministic baseline
        ("SGD", lambda lr: SGD(lr=lr), batch_size),
        ("Momentum", lambda lr: Momentum(lr=lr, beta=0.9), batch_size),
        ("Nesterov", lambda lr: Nesterov(lr=lr, beta=0.9, form="pytorch"), batch_size),
        ("AdaGrad", lambda lr: AdaGrad(lr=lr, eps=1e-10), batch_size),
        ("RMSProp", lambda lr: RMSProp(lr=lr, rho=0.9, eps=1e-8), batch_size),
        ("Adam", lambda lr: Adam(lr=lr, beta1=0.9, beta2=0.999, eps=1e-8), batch_size),
    ]

    summary = {}
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    plt.figure(figsize=(9.5, 5.5))
    styles = {
        "GD": ("#1f77b4", "-.", "D"),
        "SGD": ("#7f7f7f", "--", "o"),
        "Momentum": ("#ff7f0e", "-", "^"),
        "Nesterov": ("#9467bd", "-", "v"),
        "AdaGrad": ("#d62728", "-.", "s"),
        "RMSProp": ("#000080", ":", "p"),
        "Adam": ("#2ca02c", "-", "o"),
    }

    print("\n" + "=" * 85)
    print(f"{'Optimizer':<12} | {'Best Med Loss':<14} | {'Optimal lr':<12} | {'Grid < 0.50':<12} | {'Good lr Range (< 0.50)'}")
    print("=" * 85)

    for name, make_opt, bs in optimizers:
        medians, mins, maxs = [], [], []
        for lr in lrs:
            losses_seed = []
            for s in seeds:
                rng_w = np.random.default_rng(s)
                w0 = rng_w.normal(0.0, 0.1, size=prob.dim)
                opt = make_opt(lr)
                final_f = run_single(prob, opt, w0, n_steps=n_steps, batch_size=bs, seed=s)
                losses_seed.append(final_f)
            medians.append(float(np.median(losses_seed)))
            mins.append(float(np.min(losses_seed)))
            maxs.append(float(np.max(losses_seed)))

        medians = np.array(medians)
        mins = np.array(mins)
        maxs = np.array(maxs)
        summary[name] = {"lrs": lrs.tolist(), "median": medians.tolist(), "min": mins.tolist(), "max": maxs.tolist()}

        best_idx = int(np.argmin(medians))
        good_mask = medians < 0.50
        n_good = int(np.sum(good_mask))
        if n_good > 0:
            good_lrs = lrs[good_mask]
            range_str = f"[{good_lrs[0]:.2e}, {good_lrs[-1]:.2e}]"
        else:
            range_str = "None"

        print(f"{name:<12} | {medians[best_idx]:<14.4f} | {lrs[best_idx]:<12.2e} | {n_good:>2}/13        | {range_str}")

        color, ls, marker = styles[name]
        plt.plot(lrs, medians, linestyle=ls, marker=marker, color=color, lw=2, ms=5, label=name)
        plt.fill_between(lrs, mins, maxs, color=color, alpha=0.12)

    print("=" * 85)

    with open("results/exp06_all7_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plt.xscale("log")
    plt.ylim(0.30, 1.50)
    plt.xlabel(r"Learning rate $\eta$ (log scale)", fontsize=11)
    plt.ylabel(r"Final objective value $f(x_{200})$ (median across 5 seeds)", fontsize=11)
    plt.title("Experiment 6: Learning Rate Sensitivity Curves for All 7 Optimizers (w8a)", fontsize=12)
    plt.grid(True, which="both", ls="--", alpha=0.4)
    plt.legend(ncol=2, fontsize=9.5)
    plt.tight_layout()
    plt.savefig("figures/fig06_lr_sensitivity.png", dpi=300)
    plt.close()
    print("Saved figures/fig06_lr_sensitivity.png and results/exp06_all7_summary.json")


if __name__ == "__main__":
    main()