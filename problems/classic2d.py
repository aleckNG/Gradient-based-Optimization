import numpy as np


class Quadratic2D:
    """Elongated 2D quadratic bowl: f(x, y) = 0.5 * (mu * x^2 + L * y^2)."""

    def __init__(self, mu: float = 1.0, L: float = 20.0):
        self.mu = float(mu)
        self.L = float(L)
        self.kappa = self.L / self.mu

    def loss(self, x: np.ndarray, batch_indices: np.ndarray = None, idx: np.ndarray = None) -> float:
        x = np.asarray(x, dtype=np.float64).flatten()
        return 0.5 * (self.mu * x[0] ** 2 + self.L * x[1] ** 2)

    def grad(self, x: np.ndarray, batch_indices: np.ndarray = None, idx: np.ndarray = None) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64).flatten()
        return np.array([self.mu * x[0], self.L * x[1]], dtype=np.float64)


class Rosenbrock2D:
    """Non-convex Rosenbrock valley: f(x, y) = (1 - x)^2 + 100 * (y - x^2)^2."""

    def loss(self, x: np.ndarray, batch_indices: np.ndarray = None, idx: np.ndarray = None) -> float:
        x = np.asarray(x, dtype=np.float64).flatten()
        return float((1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2)

    def grad(self, x: np.ndarray, batch_indices: np.ndarray = None, idx: np.ndarray = None) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64).flatten()
        dx = -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] ** 2)
        dy = 200.0 * (x[1] - x[0] ** 2)
        return np.array([dx, dy], dtype=np.float64)


class Beale2D:
    """Non-convex Beale function with global minimum at (3, 0.5)."""

    def loss(self, x: np.ndarray, batch_indices: np.ndarray = None, idx: np.ndarray = None) -> float:
        x = np.asarray(x, dtype=np.float64).flatten()
        t1 = (1.5 - x[0] + x[0] * x[1]) ** 2
        t2 = (2.25 - x[0] + x[0] * (x[1] ** 2)) ** 2
        t3 = (2.625 - x[0] + x[0] * (x[1] ** 3)) ** 2
        return float(t1 + t2 + t3)

    def grad(self, x: np.ndarray, batch_indices: np.ndarray = None, idx: np.ndarray = None) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64).flatten()
        t1 = 1.5 - x[0] + x[0] * x[1]
        t2 = 2.25 - x[0] + x[0] * (x[1] ** 2)
        t3 = 2.625 - x[0] + x[0] * (x[1] ** 3)
        dx = 2 * t1 * (-1 + x[1]) + 2 * t2 * (-1 + x[1] ** 2) + 2 * t3 * (-1 + x[1] ** 3)
        dy = 2 * t1 * x[0] + 2 * t2 * (2 * x[0] * x[1]) + 2 * t3 * (3 * x[0] * (x[1] ** 2))
        return np.array([dx, dy], dtype=np.float64)
