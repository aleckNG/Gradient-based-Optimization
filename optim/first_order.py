import numpy as np
from .base import Optimizer


class GD(Optimizer):
    """
    Deterministic (batch) Gradient Descent (Part Đ).
    x_k = x_{k-1} - lr * grad
    """

    def __init__(self, lr: float = 0.01, **kwargs):
        super().__init__(lr=lr, **kwargs)

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        self._step_count += 1
        return x - self.lr * grad

    @property
    def state(self) -> dict:
        return {'step': self._step_count}


# Backward-compatible alias (root codebase used this name).
GradientDescent = GD


class SGD(Optimizer):
    """
    Stochastic Gradient Descent with optional learning-rate schedule.

    schedule: optional callable k -> lr evaluated at the 1-based step count
    (e.g. the function schedulers in optim.schedules, or any LRScheduler's
    .get_lr method / a class instance made callable).
    """

    def __init__(self, lr: float, schedule=None, **kwargs):
        super().__init__(lr=lr, has_schedule=schedule is not None, **kwargs)
        self.schedule = schedule

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        self._step_count += 1
        eta = self.schedule(self._step_count) if self.schedule is not None else self.lr
        return x - eta * grad

    @property
    def state(self) -> dict:
        return {'step': self._step_count}


class Momentum(Optimizer):
    """
    Polyak Heavy-ball Momentum (Part Đ).
    v_k = beta * v_{k-1} + grad
    x_k = x_{k-1} - lr * v_k
    """

    def __init__(self, lr: float = 0.01, beta: float = 0.9, **kwargs):
        super().__init__(lr=lr, beta=beta, **kwargs)
        self.beta = float(beta)
        self.v = None

    def reset(self):
        super().reset()
        self.v = None

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.v is None:
            self.v = np.zeros_like(x, dtype=np.float64)
        self._step_count += 1
        self.v = self.beta * self.v + grad
        return x - self.lr * self.v

    @property
    def state(self) -> dict:
        return {'step': self._step_count, 'v': None if self.v is None else self.v.copy()}


class Nesterov(Optimizer):
    """
    Nesterov Accelerated Gradient (NAG - Part Đ).

    Supports two formulations (selected via `form`):
      - 'pytorch': variable-substituted lookahead matching
        torch.optim.SGD(..., nesterov=True):
            v_k = beta * v_{k-1} + grad
            x_k = x_{k-1} - lr * (grad + beta * v_k)
      - 'classical': explicit two-sequence lookahead form, assuming `grad`
        is evaluated at the lookahead point y_k = x_k + beta * (x_k - x_{k-1}):
            x_{k+1} = y_k - lr * grad
    """

    def __init__(self, lr: float = 0.01, beta: float = 0.9, form: str = "pytorch", **kwargs):
        super().__init__(lr=lr, beta=beta, form=form, **kwargs)
        if form not in ("pytorch", "classical"):
            raise ValueError("form must be 'pytorch' or 'classical'")
        self.beta = float(beta)
        self.form = form
        self.v = None
        self.x_prev = None

    def reset(self):
        super().reset()
        self.v = None
        self.x_prev = None

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        self._step_count += 1
        if self.form == "pytorch":
            if self.v is None:
                self.v = np.zeros_like(x, dtype=np.float64)
            self.v = self.beta * self.v + grad
            return x - self.lr * (grad + self.beta * self.v)
        else:
            if self.x_prev is None:
                self.x_prev = x.copy()
            y = x + self.beta * (x - self.x_prev)
            x_next = y - self.lr * grad
            self.x_prev = x.copy()
            return x_next

    @property
    def state(self) -> dict:
        return {'step': self._step_count, 'v': None if self.v is None else self.v.copy(),
                'form': self.form}
