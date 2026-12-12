import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Ensure root directory is on PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.logger import save_run_json


def run_adam_online(T=10000, C=3.0, beta2=0.1, alpha=0.5, x0=0.0):
    """
    Run 1D Adam with beta1=0, step size alpha_t = alpha / sqrt(t),
    and projection onto [-1, 1].
    """
    x = float(x0)
    v = 0.0
    trajectory = [x]
    
    for t in range(1, T + 1):
        # Online gradient
        if t % 3 == 1:
            g = float(C)
        else:
            g = -1.0
            
        v = beta2 * v + (1.0 - beta2) * (g ** 2)
        alpha_t = alpha / np.sqrt(t)
        
        # In Reddi et al., without bias correction on v (or with, behavior is equivalent)
        step = (alpha_t / (np.sqrt(v) + 1e-12)) * g
        x = x - step
        # Projection onto [-1, 1]
        x = np.clip(x, -1.0, 1.0)
        trajectory.append(float(x))
        
    return np.array(trajectory)


def run_amsgrad_online(T=10000, C=3.0, beta2=0.1, alpha=0.5, x0=0.0):
    """
    Run 1D AMSGrad with beta1=0, step size alpha_t = alpha / sqrt(t),
    v_hat = max(v_hat, v), and projection onto [-1, 1].
    """
    x = float(x0)
    v = 0.0
    v_hat = 0.0
    trajectory = [x]
    
    for t in range(1, T + 1):
        if t % 3 == 1:
            g = float(C)
        else:
            g = -1.0
            
        v = beta2 * v + (1.0 - beta2) * (g ** 2)
        v_hat = max(v_hat, v)
        alpha_t = alpha / np.sqrt(t)
        
        step = (alpha_t / (np.sqrt(v_hat) + 1e-12)) * g
        x = x - step
        # Projection onto [-1, 1]
        x = np.clip(x, -1.0, 1.0)
        trajectory.append(float(x))
        
    return np.array(trajectory)


def run_experiment_7(T=10000, C=3.0, alpha=0.5):
    print("=" * 60)
    print("THÍ NGHIỆM 7: Phản ví dụ Adam không hội tụ & Vai trò của AMSGrad")
    print("=" * 60)
    
    beta2_critical = 1.0 / (1.0 + C ** 2)  # C=3 -> beta2 = 0.1
    print(f"Tham số bài toán: C = {C}, Nghiệm đúng x* = -1.0, Nghiệm tệ nhất x = +1.0")
    print(f"Giá trị beta2 tới hạn theo lý thuyết: 1 / (1 + C^2) = {beta2_critical:.4f}")

    # 1. Main comparison with beta2 = 0.1
    print(f"\n1. Chạy Adam và AMSGrad với beta2 = {beta2_critical}...")
    traj_adam = run_adam_online(T=T, C=C, beta2=beta2_critical, alpha=alpha)
    traj_ams = run_amsgrad_online(T=T, C=C, beta2=beta2_critical, alpha=alpha)

    print(f"  Vị trí cuối cùng của Adam:    x_T = {traj_adam[-1]:+.4f} (Trôi về +1, điểm tệ nhất!)")
    print(f"  Vị trí cuối cùng của AMSGrad: x_T = {traj_ams[-1]:+.4f} (Hội tụ về -1, nghiệm đúng!)")

    # Save JSON logs
    save_run_json(
        optimizer_name="adam",
        part="N",
        hparams={"C": C, "beta2": beta2_critical, "alpha": alpha, "beta1": 0.0},
        problem_name="online_counterexample_exp07",
        seed=0,
        n_steps=T,
        history={"trajectory": traj_adam[::10].tolist()}
    )
    save_run_json(
        optimizer_name="amsgrad",
        part="N",
        hparams={"C": C, "beta2": beta2_critical, "alpha": alpha, "beta1": 0.0},
        problem_name="online_counterexample_exp07",
        seed=0,
        n_steps=T,
        history={"trajectory": traj_ams[::10].tolist()}
    )

    # 2. Sweep beta2 across multiple values to show sensitivity
    print("\n2. Quét beta2 để chứng minh sự phụ thuộc của hiện tượng vào siêu tham số:")
    beta2_list = [0.01, 0.05, 0.1, 0.2, 0.5, 0.8, 0.999]
    sweep_results = []
    
    print("-" * 50)
    print(f"{'beta2':<10} | {'Adam x_T':<15} | {'AMSGrad x_T':<15} | {'Trạng thái'}")
    print("-" * 50)
    for b2 in beta2_list:
        ad = run_adam_online(T=T, C=C, beta2=b2, alpha=alpha)
        am = run_amsgrad_online(T=T, C=C, beta2=b2, alpha=alpha)
        status = "Adam phân kỳ (về +1)" if ad[-1] > 0.5 else "Adam hội tụ đúng (về -1)"
        print(f"{b2:<10.3f} | {ad[-1]:<15.4f} | {am[-1]:<15.4f} | {status}")
        sweep_results.append({
            "beta2": b2,
            "adam_final_x": float(ad[-1]),
            "amsgrad_final_x": float(am[-1])
        })
    print("-" * 50)

    # 3. Visualization
    os.makedirs("figures", exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Subplot 1: Trajectory x_t over t
    t_axis = np.arange(0, T + 1)
    ax1.plot(t_axis, traj_adam, label=f"Adam ($\\beta_2={beta2_critical}$)", color="crimson", linewidth=2)
    ax1.plot(t_axis, traj_ams, label=f"AMSGrad ($\\beta_2={beta2_critical}$)", color="forestgreen", linewidth=2)
    ax1.axhline(-1.0, color="green", linestyle="--", alpha=0.7, label=r"Optimal Solution $x^* = -1$")
    ax1.axhline(1.0, color="red", linestyle=":", alpha=0.7, label=r"Worst Point $x = +1$")
    ax1.set_xlabel(r"Time Step $t$", fontsize=12)
    ax1.set_ylabel(r"Parameter Value $x_t$", fontsize=12)
    ax1.set_title("Online Optimization Trajectory: Adam Drifts to +1 vs AMSGrad to -1", fontsize=13)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="center right", fontsize=10)

    # Subplot 2: Beta2 sweep final position
    b2_vals = [res["beta2"] for res in sweep_results]
    ad_finals = [res["adam_final_x"] for res in sweep_results]
    am_finals = [res["amsgrad_final_x"] for res in sweep_results]

    ax2.plot(b2_vals, ad_finals, marker="o", color="crimson", linewidth=2, label="Adam $x_T$")
    ax2.plot(b2_vals, am_finals, marker="s", color="forestgreen", linewidth=2, label="AMSGrad $x_T$")
    ax2.axvline(beta2_critical, color="purple", linestyle="--", label=rf"Threshold $\beta_2 = 1/(1+C^2) = {beta2_critical}$")
    ax2.set_xscale("log")
    ax2.set_xlabel(r"Parameter $\beta_2$ (log scale)", fontsize=12)
    ax2.set_ylabel(r"Final Iterate $x_T$", fontsize=12)
    ax2.set_title(r"Sensitivity of Final Iterate to $\beta_2$ ($C=3$)", fontsize=13)
    ax2.grid(True, which="both", linestyle="--", alpha=0.5)
    ax2.legend(fontsize=10)

    plt.tight_layout()
    fig_path = "figures/fig07_adam_counterexample.png"
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"\nĐã lưu đồ thị Thí nghiệm 7 tại {fig_path}")


if __name__ == "__main__":
    run_experiment_7()

