from abc import ABC, abstractmethod
import time
import numpy as np


class Optimizer(ABC):
    """
    Abstract base class for all optimizers.
    Strictly follows the interface contract defined in the project specification.
    """

    def __init__(self, lr: float = 1e-3, **kwargs):
        self.lr = float(lr)
        # Recorded for experiment logging (used by experiments/runner.py).
        self.hparams = {"lr": self.lr, **kwargs}
        self._step_count = 0

    @abstractmethod
    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        """
        Perform a single optimization step.
        Returns the updated parameter vector x_next.
        """
        pass

    def reset(self):
        """
        Reset internal state (momentum, second moments, step counters, etc.).
        Must be called between different runs. Subclasses overriding this
        should call super().reset() to also reset the step counter.
        """
        self._step_count = 0

    @property
    def state(self) -> dict:
        """
        Dictionary of current internal state, used for logging and debugging.
        Subclasses should override to expose their full internal state.
        """
        return {"step": self._step_count}


def run(problem, opt: Optimizer, x0: np.ndarray, n_steps: int, tol: float = 1e-8,
        batch_size: int = None, rng: np.random.Generator = None, save_trajectory: bool = False):
    """
    Standard experiment runner function shared across Part Đ and Part N.
    
    Args:
        problem: An object with methods:
                 - loss(x, batch_indices=None) -> float
                 - grad(x, batch_indices=None) -> np.ndarray
                 - n_samples (optional int for minibatch)
        opt: Instance of Optimizer subclass
        x0: Initial point (1D numpy array)
        n_steps: Maximum number of iterations
        tol: Convergence tolerance on ||grad|| (for full batch)
        batch_size: Size of minibatch (if None, full batch)
        rng: Numpy Random Generator for stochastic sampling
        save_trajectory: Whether to record all x vectors

    Returns:
        results: dict containing:
            - 'x': final parameter vector
            - 'f_history': list of loss values per step
            - 'grad_norm_history': list of gradient norm per step
            - 'time': total execution time in seconds
            - 'converged': boolean
            - 'steps': actual steps executed
            - 'trajectory': list of x_k if save_trajectory else None
    """
    opt.reset()
    x = np.array(x0, dtype=np.float64, copy=True)
    
    f_history = []
    grad_norm_history = []
    trajectory = [x.copy()] if save_trajectory else None
    
    start_time = time.perf_counter()
    converged = False
    actual_steps = 0

    has_n_samples = hasattr(problem, 'n_samples') and problem.n_samples is not None
    n_samples = problem.n_samples if has_n_samples else None

    # Initial evaluation
    init_f = float(problem.loss(x))
    init_grad = problem.grad(x)
    init_grad_norm = float(np.linalg.norm(init_grad))
    f_history.append(init_f)
    grad_norm_history.append(init_grad_norm)

    if init_grad_norm <= tol:
        converged = True
        elapsed_time = time.perf_counter() - start_time
        return {
            'x': x,
            'f_history': f_history,
            'grad_norm_history': grad_norm_history,
            'time': elapsed_time,
            'converged': converged,
            'steps': 0,
            'trajectory': trajectory
        }

    for step_idx in range(1, n_steps + 1):
        actual_steps = step_idx
        # Minibatch sampling if stochastic
        if batch_size is not None and n_samples is not None:
            if rng is None:
                rng = np.random.default_rng()
            batch_indices = rng.integers(0, n_samples, size=batch_size)
            g = problem.grad(x, batch_indices=batch_indices)
        else:
            g = problem.grad(x)

        x = opt.step(x, g)

        if save_trajectory:
            trajectory.append(x.copy())

        # Evaluate loss and full gradient norm
        current_f = float(problem.loss(x))
        f_history.append(current_f)

        if batch_size is not None:
            # For stochastic, evaluate stochastic gradient norm or full if cheap
            current_grad_norm = float(np.linalg.norm(g))
        else:
            # Full batch evaluation
            full_grad = problem.grad(x)
            current_grad_norm = float(np.linalg.norm(full_grad))
            if current_grad_norm <= tol:
                grad_norm_history.append(current_grad_norm)
                converged = True
                break

        grad_norm_history.append(current_grad_norm)

        # Numerical safety check
        if np.isnan(current_f) or np.isinf(current_f) or current_f > 1e15:
            break

    elapsed_time = time.perf_counter() - start_time

    return {
        'x': x,
        'f_history': f_history,
        'grad_norm_history': grad_norm_history,
        'time': elapsed_time,
        'converged': converged,
        'steps': actual_steps,
        'trajectory': trajectory
    }

