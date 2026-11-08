import numpy as np
from .base import Optimizer


class GradientDescent(Optimizer):
    """
    Standard Batch Gradient Descent (Part Đ).
    x_k = x_{k-1} - lr * grad
    """

    def __init__(self, lr: float = 0.01, **kwargs):
        super().__init__(lr=lr, **kwargs)
        self.t = 0

    def reset(self):
        self.t = 0

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        self.t += 1
        return x - self.lr * grad

    @property
    def state(self) -> dict:
        return {'t': self.t}


class Momentum(Optimizer):
    """
    Polyak Heavy-ball Momentum (Part Đ).
    v_k = beta * v_{k-1} + grad
    x_k = x_{k-1} - lr * v_k
    """

    def __init__(self, lr: float = 0.01, beta: float = 0.9, **kwargs):
        super().__init__(lr=lr, **kwargs)
        self.beta = float(beta)
        self.v = None
        self.t = 0

    def reset(self):
        self.v = None
        self.t = 0

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.v is None:
            self.v = np.zeros_like(x, dtype=np.float64)
        self.t += 1
        self.v = self.beta * self.v + grad
        return x - self.lr * self.v

    @property
    def state(self) -> dict:
        return {'t': self.t, 'v': None if self.v is None else self.v.copy()}


class Nesterov(Optimizer):
    """
    Nesterov Accelerated Gradient (NAG - Part Đ).
    Supports PyTorch change-of-variable formulation:
    v_k = beta * v_{k-1} + grad
    x_k = x_{k-1} - lr * (grad + beta * v_k)
    """

    def __init__(self, lr: float = 0.01, beta: float = 0.9, **kwargs):
        super().__init__(lr=lr, **kwargs)
        self.beta = float(beta)
        self.v = None
        self.t = 0

    def reset(self):
        self.v = None
        self.t = 0

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.v is None:
            self.v = np.zeros_like(x, dtype=np.float64)
        self.t += 1
        self.v = self.beta * self.v + grad
        return x - self.lr * (grad + self.beta * self.v)

    @property
    def state(self) -> dict:
        return {'t': self.t, 'v': None if self.v is None else self.v.copy()}

