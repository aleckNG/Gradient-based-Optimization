import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Ensure root directory is on PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from optim.adaptive import AdaGrad, RMSProp
from problems.logistic import LogisticRegressionProblem
from data.download_data import load_dataset
from utils.logger import save_run_json


def run_experiment_4(n_steps=400, lr=0.05, reg_lambda=1e-3, seed=42):
    print("=" * 60)
    print("THÍ NGHIỆM 4: AdaGrad tắt học và cách RMSProp khắc phục")
    print("=" * 60)

    # 1. Load sparse dataset w8a
    print("Đang nạp tập dữ liệu thưa w8a...")
    X, y = load_dataset("w8a", n_samples=5000)
    problem = LogisticRegressionProblem(X, y, reg_lambda=reg_lambda)

    # Compute high-precision optimum f* via SciPy L-BFGS-B
    print("Đang tìm nghiệm tham chiếu f* bằng L-BFGS-B (gtol=1e-12, ftol=1e-18)...")
    opt_res = problem.compute_optimal_reference()
    f_star = opt_res['f_star']
    print(f"Tham chiếu f* = {f_star:.8f}, ||grad f*|| = {opt_res['grad_norm']:.2e}")

    dim = problem.n_features
    rng = np.random.default_rng(seed)
    x0 = rng.standard_normal(dim) * 0.1

    # 2. Run AdaGrad
    adagrad = AdaGrad(lr=lr, eps=1e-10)
    x_ada = x0.copy()
    ada_loss = [problem.loss(x_ada)]
    ada_eff_lr_mean = []
    ada_eff_lr_max = []

    print("Đang chạy AdaGrad...")
    for t in range(1, n_steps + 1):
        g = problem.grad(x_ada)
        x_ada = adagrad.step(x_ada, g)
        ada_loss.append(problem.loss(x_ada))
        eff_lr = adagrad.last_effective_lr
        ada_eff_lr_mean.append(float(np.mean(eff_lr)))
        ada_eff_lr_max.append(float(np.max(eff_lr)))

    # Save AdaGrad JSON
    save_run_json(
        optimizer_name="adagrad",
        part="N",
        hparams={"lr": lr, "eps": 1e-10},
        problem_name="logistic_w8a_exp04",
        seed=seed,
        n_steps=n_steps,
        history={
            "loss": ada_loss,
            "eff_lr_mean": ada_eff_lr_mean,
            "eff_lr_max": ada_eff_lr_max,
            "f_star": f_star
        }
    )

    # 3. Run RMSProp
    rmsprop = RMSProp(lr=lr, rho=0.9, eps=1e-8)
    x_rms = x0.copy()
    rms_loss = [problem.loss(x_rms)]
    rms_eff_lr_mean = []
    rms_eff_lr_max = []

    print("Đang chạy RMSProp...")
    for t in range(1, n_steps + 1):
        g = problem.grad(x_rms)
        x_rms = rmsprop.step(x_rms, g)
        rms_loss.append(problem.loss(x_rms))
        eff_lr = rmsprop.last_effective_lr
        rms_eff_lr_mean.append(float(np.mean(eff_lr)))
        rms_eff_lr_max.append(float(np.max(eff_lr)))

    # Save RMSProp JSON
    save_run_json(
        optimizer_name="rmsprop",
        part="N",
        hparams={"lr": lr, "rho": 0.9, "eps": 1e-8},
        problem_name="logistic_w8a_exp04",
        seed=seed,
        n_steps=n_steps,
        history={
            "loss": rms_loss,
            "eff_lr_mean": rms_eff_lr_mean,
            "eff_lr_max": rms_eff_lr_max,
            "f_star": f_star
        }
    )

    # 4. Plot figures
    os.makedirs("figures", exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    steps = np.arange(1, n_steps + 1)

    # Subplot 1: Effective Learning Rate
    ax1.plot(steps, ada_eff_lr_mean, label=r"AdaGrad (mean $\eta_{eff}$)", color="crimson", linewidth=2)
    ax1.plot(steps, rms_eff_lr_mean, label=r"RMSProp (mean $\eta_{eff}$)", color="navy", linewidth=2)
    ax1.set_xlabel(r"Số bước lặp $k$", fontsize=12)
    ax1.set_ylabel(r"Bước học hiệu dụng $\eta_{eff} = \eta / (\sqrt{v_k} + \epsilon)$", fontsize=12)
    ax1.set_title("Sự suy giảm bước học hiệu dụng: AdaGrad vs RMSProp", fontsize=13)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(fontsize=11)

    # Subplot 2: Sub-optimality gap log(f(x_k) - f*)
    ada_gap = [max(1e-15, l - f_star) for l in ada_loss]
    rms_gap = [max(1e-15, l - f_star) for l in rms_loss]

    steps_loss = np.arange(0, n_steps + 1)
    ax2.semilogy(steps_loss, ada_gap, label="AdaGrad", color="crimson", linewidth=2)
    ax2.semilogy(steps_loss, rms_gap, label="RMSProp", color="navy", linewidth=2)
    ax2.set_xlabel("Số bước lặp $k$", fontsize=12)
    ax2.set_ylabel("Sai số mục tiêu $f(x_k) - f^*$ (log scale)", fontsize=12)
    ax2.set_title("Đường cong hội tụ tới nghiệm tối ưu $f^*$", fontsize=13)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(fontsize=11)

    plt.tight_layout()
    fig_path = "figures/fig04_adagrad_decay.png"
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Đã lưu đồ thị Thí nghiệm 4 tại {fig_path}")


if __name__ == "__main__":
    run_experiment_4()

