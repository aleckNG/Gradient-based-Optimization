import time
import json
import os
import subprocess
import numpy as np
import scipy

def _get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"

def run(problem, opt, x0: np.ndarray, n_steps: int, tol: float = 1e-8, batch_size: int = None, seed: int = 0, log_path: str = None, part: str = "D") -> dict:
    opt.reset()
    rng = np.random.default_rng(seed)
    x = np.array(x0, dtype=np.float64, copy=True)
    f_init = float(problem.loss(x))
    g_init = problem.grad(x)
    loss_hist = [f_init]
    grad_norm_hist = [float(np.linalg.norm(g_init))]
    t_start = time.perf_counter()
    n_samples = getattr(problem, "n_samples", None)

    for k in range(1, n_steps + 1):
        if batch_size is not None and n_samples is not None and batch_size < n_samples:
            idx = rng.choice(n_samples, size=batch_size, replace=False)
            g = problem.grad(x, batch_indices=idx)
        else:
            g = problem.grad(x)
        x = opt.step(x, g)
        f_val = float(problem.loss(x))
        g_norm = float(np.linalg.norm(problem.grad(x)))
        loss_hist.append(f_val)
        grad_norm_hist.append(g_norm)
        if np.isnan(f_val) or np.isinf(f_val) or f_val > 1e12:
            break
        if tol is not None and f_val <= tol:
            break

    elapsed = time.perf_counter() - t_start
    record = {"optimizer": opt.__class__.__name__.lower(), "part": part,"hparams": opt.hparams, "seed": seed, "batch_size": batch_size, "n_steps_run": len(loss_hist) - 1, "elapsed_sec": elapsed,"loss_hist": loss_hist, "grad_norm_hist": grad_norm_hist,"final_x": x.tolist(),"commit": _get_git_commit(),"versions": {"numpy": np.__version__, "scipy": scipy.__version__},}
    if log_path is not None:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)

    return record