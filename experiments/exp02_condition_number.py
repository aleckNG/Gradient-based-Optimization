import os
import numpy as np
import matplotlib.pyplot as plt
from problems.quadratic import LeastSquaresProblem
from optim.first_order import GD, Nesterov
from experiments.runner import run

def r2_score(x: np.ndarray, y: np.ndarray) -> float:
    coeffs = np.polyfit(x, y, deg=1)
    y_pred = np.polyval(coeffs, x)
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return float(1.0 - ss_res / ss_tot)

def main():
    kappas = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000], dtype=np.float64)
    rng = np.random.default_rng(7)
    x0 = rng.standard_normal(50)

    gd_iters, nag_iters = [], []

    for kap in kappas:
        prob = LeastSquaresProblem(n=200, d=50, kappa=kap, mu=1.0, seed=7)
        target = 1e-8 * prob.loss(x0)

        # Theoretical optimal GD
        opt_gd = GD(lr=2.0 / (prob.L + prob.mu))
        res_gd = run(prob, opt_gd, x0, n_steps=15000, tol=target, seed=0,
                     log_path=f"results/exp02_gd_k_{int(kap)}.json", part="D")
        gd_iters.append(res_gd["n_steps_run"])

        # Theoretical optimal Nesterov: lr = 1/L, beta = (sqrt(kappa)-1)/(sqrt(kappa)+1)
        beta_nag = (np.sqrt(kap) - 1.0) / (np.sqrt(kap) + 1.0)
        opt_nag = Nesterov(lr=1.0 / prob.L, beta=beta_nag, form="pytorch")
        res_nag = run(prob, opt_nag, x0, n_steps=15000, tol=target, seed=0,
                      log_path=f"results/exp02_nag_k_{int(kap)}.json", part="D")
        nag_iters.append(res_nag["n_steps_run"])

    gd_iters = np.array(gd_iters, dtype=np.float64)
    nag_iters = np.array(nag_iters, dtype=np.float64)
    sqrt_kappas = np.sqrt(kappas)

    r2_gd_k = r2_score(kappas, gd_iters)
    r2_nag_sqrtk = r2_score(sqrt_kappas, nag_iters)
    r2_gd_sqrtk = r2_score(sqrt_kappas, gd_iters)
    r2_nag_k = r2_score(kappas, nag_iters)

    print(f"R2 GD vs kappa (True):          {r2_gd_k:.6f}")
    print(f"R2 NAG vs sqrt(kappa) (True):   {r2_nag_sqrtk:.6f}")
    print(f"R2 GD vs sqrt(kappa) (Control): {r2_gd_sqrtk:.6f}")
    print(f"R2 NAG vs kappa (Control):      {r2_nag_k:.6f}")

    os.makedirs("figures", exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    # (a) GD vs kappa
    axes[0, 0].plot(kappas, gd_iters, "o-", color="#1f77b4", lw=2)
    axes[0, 0].set_title(f"(a) GD Iterations vs. $\\kappa$ (True: $R^2 = {r2_gd_k:.4f}$)")
    axes[0, 0].set_xlabel(r"Condition number $\kappa$")
    axes[0, 0].set_ylabel("Iterations to $10^{-8}$ rel. loss")

    # (b) NAG vs sqrt(kappa)
    axes[0, 1].plot(sqrt_kappas, nag_iters, "s-", color="#2ca02c", lw=2)
    axes[0, 1].set_title(f"(b) Nesterov Iterations vs. $\\sqrt{{\\kappa}}$ (True: $R^2 = {r2_nag_sqrtk:.4f}$)")
    axes[0, 1].set_xlabel(r"$\sqrt{\kappa}$")
    axes[0, 1].set_ylabel("Iterations to $10^{-8}$ rel. loss")

    # (c) Control: GD vs sqrt(kappa)
    axes[1, 0].plot(sqrt_kappas, gd_iters, "o--", color="#d62728", lw=2)
    axes[1, 0].set_title(f"(c) Control: GD vs. $\\sqrt{{\\kappa}}$ (Curved: $R^2 = {r2_gd_sqrtk:.4f}$)")
    axes[1, 0].set_xlabel(r"$\sqrt{\kappa}$")
    axes[1, 0].set_ylabel("Iterations")

    # (d) Control: NAG vs kappa
    axes[1, 1].plot(kappas, nag_iters, "s--", color="#ff7f0e", lw=2)
    axes[1, 1].set_title(f"(d) Control: Nesterov vs. $\\kappa$ (Curved: $R^2 = {r2_nag_k:.4f}$)")
    axes[1, 1].set_xlabel(r"Condition number $\kappa$")
    axes[1, 1].set_ylabel("Iterations")

    for ax in axes.flat:
        ax.grid(True, ls="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("figures/fig02_condition_number.png", dpi=300)
    plt.close()
    print("Saved figures/fig02_condition_number.png")

if __name__ == "__main__":
    main()