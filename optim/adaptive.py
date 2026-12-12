import numpy as np
from .base import Optimizer


class AdaGrad(Optimizer):
    """
    AdaGrad optimizer (Duchi et al., 2011).
    Accumulates squared gradients coordinate-wise to adapt learning rate.
    """

    def __init__(self, lr: float = 0.01, eps: float = 1e-10, lr_scheduler=None, **kwargs):
        super().__init__(lr=lr, **kwargs)
        self.eps = float(eps)
        self.lr_scheduler = lr_scheduler
        self.s = None
        self.t = 0
        self.last_effective_lr = None

    def reset(self):
        super().reset()
        self.s = None
        self.t = 0
        self.last_effective_lr = None

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.s is None:
            self.s = np.zeros_like(x, dtype=np.float64)

        self.t += 1
        current_lr = self.lr if self.lr_scheduler is None else self.lr_scheduler.get_lr(self.t)

        # Coordinate-wise squared gradient accumulation
        self.s += grad ** 2

        # Effective learning rate: eps is strictly outside the sqrt
        denom = np.sqrt(self.s) + self.eps
        self.last_effective_lr = current_lr / denom

        x_next = x - self.last_effective_lr * grad
        return x_next

    @property
    def state(self) -> dict:
        return {
            't': self.t,
            's': None if self.s is None else self.s.copy(),
            'last_effective_lr': None if self.last_effective_lr is None else self.last_effective_lr.copy()
        }


class RMSProp(Optimizer):
    """
    RMSProp optimizer (Hinton, 2012).
    Uses exponential moving average of squared gradients to prevent vanishing learning rate.
    """

    def __init__(self, lr: float = 0.01, rho: float = 0.9, eps: float = 1e-8, lr_scheduler=None, **kwargs):
        super().__init__(lr=lr, **kwargs)
        self.rho = float(rho)
        self.eps = float(eps)
        self.lr_scheduler = lr_scheduler
        self.v = None
        self.t = 0
        self.last_effective_lr = None

    def reset(self):
        super().reset()
        self.v = None
        self.t = 0
        self.last_effective_lr = None

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.v is None:
            self.v = np.zeros_like(x, dtype=np.float64)

        self.t += 1
        current_lr = self.lr if self.lr_scheduler is None else self.lr_scheduler.get_lr(self.t)

        # EMA of squared gradients
        self.v = self.rho * self.v + (1.0 - self.rho) * (grad ** 2)

        denom = np.sqrt(self.v) + self.eps
        self.last_effective_lr = current_lr / denom

        x_next = x - self.last_effective_lr * grad
        return x_next

    @property
    def state(self) -> dict:
        return {
            't': self.t,
            'v': None if self.v is None else self.v.copy(),
            'last_effective_lr': None if self.last_effective_lr is None else self.last_effective_lr.copy()
        }


class Adam(Optimizer):
    """
    Adam optimizer (Kingma & Ba, 2015).
    Combines first-moment momentum with second-moment RMSProp scaling and bias correction.
    """

    def __init__(self, lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999,
                 eps: float = 1e-8, bias_correction: bool = True, lr_scheduler=None, **kwargs):
        super().__init__(lr=lr, **kwargs)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.bias_correction = bias_correction
        self.lr_scheduler = lr_scheduler
        self.m = None
        self.v = None
        self.t = 0

    def reset(self):
        super().reset()
        self.m = None
        self.v = None
        self.t = 0

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.m is None:
            self.m = np.zeros_like(x, dtype=np.float64)
            self.v = np.zeros_like(x, dtype=np.float64)

        self.t += 1
        current_lr = self.lr if self.lr_scheduler is None else self.lr_scheduler.get_lr(self.t)

        # Update biased first moment and second raw moment
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * (grad ** 2)

        if self.bias_correction:
            # Bias correction formulas
            bias_corr1 = 1.0 - (self.beta1 ** self.t)
            bias_corr2 = 1.0 - (self.beta2 ** self.t)
            
            m_hat = self.m / bias_corr1
            v_hat = self.v / bias_corr2
            denom = np.sqrt(v_hat) + self.eps
            step_update = (current_lr / denom) * m_hat
        else:
            denom = np.sqrt(self.v) + self.eps
            step_update = (current_lr / denom) * self.m

        x_next = x - step_update
        return x_next

    @property
    def state(self) -> dict:
        return {
            't': self.t,
            'm': None if self.m is None else self.m.copy(),
            'v': None if self.v is None else self.v.copy()
        }


class AMSGrad(Optimizer):
    """
    AMSGrad optimizer (Reddi, Kale, Kumar, 2018).
    Maintains maximum of past second moment estimates to fix non-convergence of Adam.
    """

    def __init__(self, lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999,
                 eps: float = 1e-8, bias_correction: bool = True, lr_scheduler=None, **kwargs):
        super().__init__(lr=lr, **kwargs)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.bias_correction = bias_correction
        self.lr_scheduler = lr_scheduler
        self.m = None
        self.v = None
        self.v_hat_max = None
        self.t = 0

    def reset(self):
        super().reset()
        self.m = None
        self.v = None
        self.v_hat_max = None
        self.t = 0

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.m is None:
            self.m = np.zeros_like(x, dtype=np.float64)
            self.v = np.zeros_like(x, dtype=np.float64)
            self.v_hat_max = np.zeros_like(x, dtype=np.float64)

        self.t += 1
        current_lr = self.lr if self.lr_scheduler is None else self.lr_scheduler.get_lr(self.t)

        self.m = self.beta1 * self.m + (1.0 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * (grad ** 2)

        # Monotonically increasing second moment
        self.v_hat_max = np.maximum(self.v_hat_max, self.v)

        if self.bias_correction:
            bias_corr1 = 1.0 - (self.beta1 ** self.t)
            bias_corr2 = 1.0 - (self.beta2 ** self.t)
            m_hat = self.m / bias_corr1
            denom = (np.sqrt(self.v_hat_max) / np.sqrt(bias_corr2)) + self.eps
            step_update = (current_lr / denom) * m_hat
        else:
            denom = np.sqrt(self.v_hat_max) + self.eps
            step_update = (current_lr / denom) * self.m

        x_next = x - step_update
        return x_next

    @property
    def state(self) -> dict:
        return {
            't': self.t,
            'm': None if self.m is None else self.m.copy(),
            'v': None if self.v is None else self.v.copy(),
            'v_hat_max': None if self.v_hat_max is None else self.v_hat_max.copy()
        }


class AdamW(Optimizer):
    """
    AdamW optimizer (Loshchilov & Hutter, 2019).
    Decouples weight decay from gradient update.
    Crucial: weight decay rate is multiplied by learning rate lr.
    """

    def __init__(self, lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999,
                 eps: float = 1e-8, weight_decay: float = 0.01, lr_scheduler=None, **kwargs):
        super().__init__(lr=lr, **kwargs)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.lr_scheduler = lr_scheduler
        self.m = None
        self.v = None
        self.t = 0

    def reset(self):
        super().reset()
        self.m = None
        self.v = None
        self.t = 0

    def step(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.m is None:
            self.m = np.zeros_like(x, dtype=np.float64)
            self.v = np.zeros_like(x, dtype=np.float64)

        self.t += 1
        current_lr = self.lr if self.lr_scheduler is None else self.lr_scheduler.get_lr(self.t)

        # 1. Decoupled weight decay step (directly scales x by (1 - lr * weight_decay))
        x_decayed = x * (1.0 - current_lr * self.weight_decay)

        # 2. Standard Adam moment updates
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * (grad ** 2)

        bias_corr1 = 1.0 - (self.beta1 ** self.t)
        bias_corr2 = 1.0 - (self.beta2 ** self.t)

        m_hat = self.m / bias_corr1
        v_hat = self.v / bias_corr2
        denom = np.sqrt(v_hat) + self.eps

        x_next = x_decayed - (current_lr / denom) * m_hat
        return x_next

    @property
    def state(self) -> dict:
        return {
            't': self.t,
            'm': None if self.m is None else self.m.copy(),
            'v': None if self.v is None else self.v.copy()
        }

