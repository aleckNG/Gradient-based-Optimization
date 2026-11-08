import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Ensure root directory is on PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from optim.adaptive import Adam
from problems.logistic import LogisticRegressionProblem
from data.download_data import load_dataset
from utils.logger import save_run_json


def run_experiment_5(n_steps=150, lr=0.01, seed=42):
    print("=" * 60)
    print("THÍ NGHIỆM 5: Tác dụng của hiệu chỉnh chệch trong Adam")
    print("=" * 60)

    # 1. Load dataset
    print("Đang nạp dữ liệu w8a...")
    X, y = load_dataset("w8a", n_samples=3000)
    problem = LogisticRegressionProblem(X, y, reg_lambda=1e-3)

    dim = problem.n_features
    rng = np.random.default_rng(seed)
    x0 = rng.standard_normal(dim) * 0.1

    # 2. Run Adam WITH bias correction
    adam_corrected = Adam(lr=lr, beta1=0.9, beta2=0.999, eps=1e-8, bias_correction=True)
    x_corr = x0.copy()
    loss_corr = [problem.loss(x_corr)]
    step_norm_corr = []

    print("Đang chạy Adam CÓ hiệu chỉnh chệch (Bias Correction = True)...")
    for t in range(1, n_steps + 1):
        g = problem.grad(x_corr)
        x_prev = x_corr.copy()
        x_corr = adam_corrected.step(x_corr, g)
        loss_corr.append(problem.loss(x_corr))
        step_norm_corr.append(float(np.linalg.norm(x_corr - x_prev)))

    # Save JSON
    save_run_json(
        optimizer_name="adam_bias_corrected",
        part="N",
        hparams={"lr": lr, "beta1": 0.9, "beta2": 0.999, "bias_correction": True},
        problem_name="logistic_exp05",
        seed=seed,
        n_steps=n_steps,
        history={"loss": loss_corr, "step_norm": step_norm_corr}
    )

    # 3. Run Adam WITHOUT bias correction
    adam_uncorrected = Adam(lr=lr, beta1=0.9, beta2=0.999, eps=1e-8, bias_correction=False)
    x_uncorr = x0.copy()
    loss_uncorr = [problem.loss(x_uncorr)]
    step_norm_uncorr = []

    print("Đang chạy Adam KHÔNG CÓ hiệu chỉnh chệch (Bias Correction = False)...")
    for t in range(1, n_steps + 1):
        g = problem.grad(x_uncorr)
        x_prev = x_uncorr.copy()
        x_uncorr = adam_uncorrected.step(x_uncorr, g)
        loss_uncorr.append(problem.loss(x_uncorr))
        step_norm_uncorr.append(float(np.linalg.norm(x_uncorr - x_prev)))

    # Save JSON
    save_run_json(
        optimizer_name="adam_no_bias_correction",
        part="N",
        hparams={"lr": lr, "beta1": 0.9, "beta2": 0.999, "bias_correction": False},
        problem_name="logistic_exp05",
        seed=seed,
        n_steps=n_steps,
        history={"loss": loss_uncorr, "step_norm": step_norm_uncorr}
    )

    # 4. Visualization
    os.makedirs("figures", exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Subplot 1: Initial Step Norms (First 40 steps)
    first_k = min(40, n_steps)
    steps_k = np.arange(1, first_k + 1)
    ax1.plot(steps_k, step_norm_corr[:first_k], marker="o", label="Adam (Có hiệu chỉnh chệch)", color="forestgreen", linewidth=2)
    ax1.plot(steps_k, step_norm_uncorr[:first_k], marker="s", label="Adam (Bỏ hiệu chỉnh chệch)", color="darkorange", linewidth=2)
    ax1.set_xlabel(r"Bước lặp đầu tiên $t$", fontsize=12)
    ax1.set_ylabel(r"Độ lớn bước nhảy $\|\Delta x_t\|_2$", fontsize=12)
    ax1.set_title(f"Độ lớn bước cập nhật ở {first_k} bước đầu", fontsize=13)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(fontsize=11)

    # Subplot 2: Loss Convergence
    steps_loss = np.arange(0, n_steps + 1)
    ax2.plot(steps_loss, loss_corr, label="Adam (Có hiệu chỉnh chệch)", color="forestgreen", linewidth=2)
    ax2.plot(steps_loss, loss_uncorr, label="Adam (Bỏ hiệu chỉnh chệch)", color="darkorange", linewidth=2)
    ax2.set_xlabel("Số bước lặp $k$", fontsize=12)
    ax2.set_ylabel("Hàm mất mát $f(x_k)$", fontsize=12)
    ax2.set_title("Quá trình hội tụ: hiện tượng trễ khi thiếu hiệu chỉnh chệch", fontsize=13)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(fontsize=11)

    plt.tight_layout()
    fig_path = "figures/fig05_bias_correction.png"
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Đã lưu đồ thị Thí nghiệm 5 tại {fig_path}")


if __name__ == "__main__":
    run_experiment_5()

