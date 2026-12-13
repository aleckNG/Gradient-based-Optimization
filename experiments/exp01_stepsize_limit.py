import os
import numpy as np
import matplotlib.pyplot as plt
from problems.quadratic import LeastSquaresProblem
from optim.first_order import GD
from experiments.runner import run

def main():
    prob = LeastSquaresProblem(n=200, d=50, kappa=10.0, mu=1.0, seed=42)
    rng = np.random.default_rng(42)
    x0 = rng.standard_normal(50)
    lrs = np.linspace(0.05, 0.25, 21)
    final_losses = []
    n_steps = 80

    for lr in lrs:
        opt = GD(lr=lr)
        res = run(prob, opt, x0, n_steps=n_steps, tol=None, seed=0,
                  log_path=f"results/exp01_gd_lr_{lr:.3f}.json", part="D")
        final_losses.append(res["loss_hist"][-1])

    os.makedirs("figures", exist_ok=True)
    plt.figure(figsize=(7.5, 4.5))
    plt.semilogy(lrs, final_losses, "o-", color="#1f77b4", lw=2, label="GD final loss $f(x_{80})$")
    plt.axvline(2.0 / prob.L, color="#d62728", linestyle="--", lw=2,
                label=r"Stability threshold $\eta = 2/L = 0.20$")
    plt.axvline(2.0 / (prob.L + prob.mu), color="#2ca02c", linestyle=":", lw=2,
                label=r"Optimal $\eta^* = 2/(L+\mu) \approx 0.182$")
    plt.xlabel(r"Learning rate $\eta$", fontsize=11)
    plt.ylabel(r"Objective value $f(x_{80})$ (log scale)", fontsize=11)
    plt.title(r"Experiment 1: GD Stability Boundary ($\mu=1, \kappa=10 \Rightarrow L=10$)", fontsize=12)
    plt.grid(True, which="both", ls="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/fig01_stepsize_limit.png", dpi=300)
    plt.close()
    print("Saved figures/fig01_stepsize_limit.png")

if __name__ == "__main__":
    main()
