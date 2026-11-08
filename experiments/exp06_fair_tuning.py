import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Ensure root directory is on PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from optim.adaptive import AdaGrad, RMSProp, Adam
from problems.logistic import LogisticRegressionProblem
from data.download_data import load_dataset
from utils.logger import save_run_json


# Minimal First-Order SGD / GD for fair comparison baseline
from optim.base import Optimizer


class SGD(Optimizer):
    def __init__(self, lr=0.01, **kwargs):
        super().__init__(lr=lr, **kwargs)

    def reset(self):
        pass

    def step(self, x, grad):
        return x - self.lr * grad

    @property
    def state(self):
        return {}


def run_experiment_6(n_steps=200, batch_size=128, n_seeds=5):
    print("=" * 60)
    print("THÍ NGHIỆM 6: Giao thức dò bước học công bằng & Đồ thị độ nhạy")
    print("=" * 60)

    # 1. Load dataset
    print("Đang nạp tập dữ liệu thưa w8a...")
    X, y = load_dataset("w8a", n_samples=3000)
    problem = LogisticRegressionProblem(X, y, reg_lambda=1e-3)
    n_samples, dim = problem.n_samples, problem.n_features

    # 13 log-spaced learning rates from 10^-5 to 1.0 (Section 7)
    lr_grid = np.logspace(-5, 0, 13)
    print(f"Lưới 13 bước học: {[f'{lr:.1e}' for lr in lr_grid]}")

    optimizers_to_tune = {
        "SGD": lambda lr: SGD(lr=lr),
        "AdaGrad": lambda lr: AdaGrad(lr=lr, eps=1e-10),
        "RMSProp": lambda lr: RMSProp(lr=lr, rho=0.9, eps=1e-8),
        "Adam": lambda lr: Adam(lr=lr, beta1=0.9, beta2=0.999, eps=1e-8)
    }

    results_summary = {opt_name: {"lrs": lr_grid, "medians": [], "mins": [], "maxs": []} for opt_name in optimizers_to_tune}

    seeds = list(range(n_seeds))

    for opt_name, opt_fn in optimizers_to_tune.items():
        print(f"\n---> Đang dò bước học cho: {opt_name}")
        for lr in lr_grid:
            final_losses = []
            for seed in seeds:
                rng = np.random.default_rng(seed)
                x0 = rng.standard_normal(dim) * 0.05
                opt = opt_fn(lr)

                x = x0.copy()
                loss_hist = [problem.loss(x)]

                for step in range(1, n_steps + 1):
                    # Minibatch sampling
                    batch_idx = rng.integers(0, n_samples, size=batch_size)
                    g = problem.grad(x, batch_indices=batch_idx)
                    x = opt.step(x, g)
                    # Monitor loss periodically or at the end
                    if step == n_steps:
                        final_loss = problem.loss(x)
                        # Numerical guard for diverging runs
                        if np.isnan(final_loss) or np.isinf(final_loss) or final_loss > 10.0:
                            final_loss = 10.0
                        final_losses.append(final_loss)
                        loss_hist.append(final_loss)

                # Save raw JSON run
                save_run_json(
                    optimizer_name=opt_name,
                    part="N",
                    hparams={"lr": float(lr), "batch_size": batch_size},
                    problem_name="logistic_exp06_tuning",
                    seed=seed,
                    n_steps=n_steps,
                    history={"final_loss": float(final_losses[-1])}
                )

            med = float(np.median(final_losses))
            mn = float(np.min(final_losses))
            mx = float(np.max(final_losses))
            results_summary[opt_name]["medians"].append(med)
            results_summary[opt_name]["mins"].append(mn)
            results_summary[opt_name]["maxs"].append(mx)

            print(f"  lr = {lr:8.1e} | median loss = {med:8.4f} (min: {mn:.4f}, max: {mx:.4f})")

    # Visualization: Learning Rate Sensitivity Curves
    os.makedirs("figures", exist_ok=True)
    plt.figure(figsize=(10, 6))

    colors = {
        "SGD": "gray",
        "AdaGrad": "crimson",
        "RMSProp": "navy",
        "Adam": "forestgreen"
    }
    styles = {
        "SGD": "--",
        "AdaGrad": "-.",
        "RMSProp": ":",
        "Adam": "-"
    }

    for opt_name, data in results_summary.items():
        lrs = data["lrs"]
        medians = np.array(data["medians"])
        mins = np.array(data["mins"])
        maxs = np.array(data["maxs"])
        c = colors[opt_name]

        plt.plot(lrs, medians, label=opt_name, color=c, linestyle=styles[opt_name], linewidth=2.5, marker="o")
        plt.fill_between(lrs, mins, maxs, color=c, alpha=0.15)

    plt.xscale("log")
    plt.xlabel("Bước học $\eta$ (log scale)", fontsize=13)
    plt.ylabel("Giá trị hàm mất mát sau $N$ bước $f(x_N)$", fontsize=13)
    plt.title("Đồ thị độ nhạy bước học (Learning Rate Sensitivity Curve)", fontsize=14)
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.ylim(0.2, 2.5)
    plt.legend(fontsize=12)

    fig_path = "figures/fig06_lr_sensitivity.png"
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"\nĐã lưu đồ thị Thí nghiệm 6 tại {fig_path}")


if __name__ == "__main__":
    run_experiment_6()

