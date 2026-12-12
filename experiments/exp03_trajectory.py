import os
import numpy as np
import matplotlib.pyplot as plt
from problems.classic2d import Quadratic2D, Rosenbrock2D
from optim.first_order import GD, Momentum, Nesterov

def trace_2d(problem, opt, x0: np.ndarray, n_steps: int) -> np.ndarray:
    opt.reset()
    x = x0.copy()
    traj = [x.copy()]
    for _ in range(n_steps):
        g = problem.grad(x)
        x = opt.step(x, g)
        traj.append(x.copy())
        if np.linalg.norm(x) > 50:
            break
    return np.array(traj)

def main():
    os.makedirs("figures", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel (a): Ill-conditioned Quadratic (mu=1, L=20)
    quad = Quadratic2D(mu=1.0, L=20.0)
    x0_q = np.array([-3.5, 1.8])
    xg = np.linspace(-4.0, 4.0, 200)
    yg = np.linspace(-2.5, 2.5, 200)
    X, Y = np.meshgrid(xg, yg)
    Z = 0.5 * (quad.mu * X ** 2 + quad.L * Y ** 2)

    axes[0].contour(X, Y, Z, levels=np.geomspace(0.05, 35, 15), cmap="Greys", alpha=0.6)
    t_gd = trace_2d(quad, GD(lr=0.09), x0_q, 40)
    t_mom = trace_2d(quad, Momentum(lr=0.09, beta=0.6), x0_q, 40)
    t_nag = trace_2d(quad, Nesterov(lr=0.05, beta=0.63, form="pytorch"), x0_q, 40)

    axes[0].plot(t_gd[:, 0], t_gd[:, 1], "o-", ms=3, lw=1.5, label="GD (zigzag)")
    axes[0].plot(t_mom[:, 0], t_mom[:, 1], "s-", ms=3, lw=1.5, label="Momentum")
    axes[0].plot(t_nag[:, 0], t_nag[:, 1], "^-", ms=3, lw=1.5, label="Nesterov")
    axes[0].plot(0, 0, "r*", ms=12, label="Optimum (0, 0)")
    axes[0].set_title(r"(a) Ill-Conditioned Quadratic ($\kappa = 20$)")
    axes[0].set_xlabel("$x_1$")
    axes[0].set_ylabel("$x_2$")
    axes[0].legend()

    # Panel (b): Non-convex Rosenbrock
    rosen = Rosenbrock2D()
    x0_r = np.array([-1.2, 1.0])
    xr = np.linspace(-1.5, 1.5, 200)
    yr = np.linspace(-0.5, 2.0, 200)
    XR, YR = np.meshgrid(xr, yr)
    ZR = (1.0 - XR) ** 2 + 100.0 * (YR - XR ** 2) ** 2

    axes[1].contour(XR, YR, ZR, levels=np.geomspace(0.1, 300, 18), cmap="Greys", alpha=0.6)
    r_gd = trace_2d(rosen, GD(lr=0.0015), x0_r, 300)
    r_mom = trace_2d(rosen, Momentum(lr=0.0015, beta=0.85), x0_r, 300)
    r_nag = trace_2d(rosen, Nesterov(lr=0.0015, beta=0.85, form="pytorch"), x0_r, 300)

    axes[1].plot(r_gd[:, 0], r_gd[:, 1], "-", lw=1.5, label="GD")
    axes[1].plot(r_mom[:, 0], r_mom[:, 1], "-", lw=1.5, label="Momentum (overshoot)")
    axes[1].plot(r_nag[:, 0], r_nag[:, 1], "-", lw=1.5, label="Nesterov (lookahead)")
    axes[1].plot(1, 1, "r*", ms=12, label="Optimum (1, 1)")
    axes[1].set_title("(b) Rosenbrock Valley (300 steps)")
    axes[1].set_xlabel("$x_1$")
    axes[1].set_ylabel("$x_2$")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("figures/fig03_trajectories.png", dpi=300)
    plt.close()
    print("Saved figures/fig03_trajectories.png")

if __name__ == "__main__":
    main()