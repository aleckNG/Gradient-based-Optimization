from abc import ABC, abstractmethod


class LRScheduler(ABC):
    @abstractmethod
    def get_lr(self, step: int) -> float:
        """Calculate learning rate at 1-based step."""
        pass


class ConstantLR(LRScheduler):
    def __init__(self, lr: float):
        self.lr = float(lr)

    def get_lr(self, step: int) -> float:
        return self.lr


class StepDecayLR(LRScheduler):
    """
    Step decay: multiply learning rate by gamma every step_size steps.
    """
    def __init__(self, initial_lr: float, step_size: int = 100, gamma: float = 0.5):
        self.initial_lr = float(initial_lr)
        self.step_size = max(1, int(step_size))
        self.gamma = float(gamma)

    def get_lr(self, step: int) -> float:
        power = (max(1, step) - 1) // self.step_size
        return self.initial_lr * (self.gamma ** power)


class InverseSqrtLR(LRScheduler):
    """
    Learning rate decay proportional to 1 / sqrt(t).
    Frequently used in online optimization and AdaGrad/Adam theoretical proofs.
    """
    def __init__(self, initial_lr: float, alpha: float = 1.0):
        self.initial_lr = float(initial_lr)
        self.alpha = float(alpha)

    def get_lr(self, step: int) -> float:
        t = max(1, step)
        return self.initial_lr * self.alpha / (t ** 0.5)


class StronglyConvexDecayLR(LRScheduler):
    """
    Learning rate decay for strongly convex problems with SGD:
    eta_k = c / (mu * k) or 2 / (mu * (k + gamma)).
    Guarantees O(1/k) rate.
    """
    def __init__(self, mu: float, c: float = 2.0, gamma: float = 0.0):
        self.mu = float(mu)
        self.c = float(c)
        self.gamma = float(gamma)

    def get_lr(self, step: int) -> float:
        k = max(1, step)
        return self.c / (self.mu * (k + self.gamma))

