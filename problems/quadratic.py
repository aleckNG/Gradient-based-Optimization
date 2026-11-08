import numpy as np


class QuadraticLeastSquares:
    """
    Least squares quadratic problem (Tier 1):
    f(x) = (1 / (2*n)) * ||Ax - b||_2^2
    grad f(x) = (1 / n) * A^T (Ax - b)
    Guarantees mu = 1.0, L = kappa, condition number kappa = L / mu.
    """

    def __init__(self, n_samples: int = 500, n_features: int = 50, kappa: float = 10.0, mu: float = 1.0, seed: int = 42):
        self.n_samples = n_samples
        self.n_features = n_features
        self.kappa = float(kappa)
        self.mu = float(mu)
        self.L = self.kappa * self.mu

        rng = np.random.default_rng(seed)

        # Generate eigenvalues for A^T A / n in [mu, L]
        # Log-spaced spectrum
        eigenvalues = np.logspace(np.log10(self.mu), np.log10(self.L), n_features)
        singular_values = np.sqrt(eigenvalues * n_samples)

        # Random orthogonal matrices U and V
        H1 = rng.standard_normal((n_samples, n_samples))
        Q_U, _ = np.linalg.qr(H1)
        U = Q_U[:, :n_features]

        H2 = rng.standard_normal((n_features, n_features))
        V, _ = np.linalg.qr(H2)

        # Construct A = U @ diag(singular_values) @ V^T
        self.A = (U * singular_values) @ V.T

        # Optimal solution x*
        self.x_star = rng.standard_normal(n_features)
        self.b = self.A @ self.x_star  # f(x*) = 0

    def loss(self, x: np.ndarray, batch_indices: np.ndarray = None) -> float:
        x = np.asarray(x, dtype=np.float64).flatten()
        if batch_indices is None:
            A_sub = self.A
            b_sub = self.b
            n_sub = self.n_samples
        else:
            A_sub = self.A[batch_indices]
            b_sub = self.b[batch_indices]
            n_sub = len(batch_indices)

        residual = A_sub @ x - b_sub
        return float(np.sum(residual ** 2) / (2.0 * n_sub))

    def grad(self, x: np.ndarray, batch_indices: np.ndarray = None) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64).flatten()
        if batch_indices is None:
            A_sub = self.A
            b_sub = self.b
            n_sub = self.n_samples
        else:
            A_sub = self.A[batch_indices]
            b_sub = self.b[batch_indices]
            n_sub = len(batch_indices)

        residual = A_sub @ x - b_sub
        return (A_sub.T @ residual) / n_sub

