import numpy as np


class LeastSquaresProblem:
    """
    Finite-sum quadratic (least squares) problem (Tier 1):
        f(x) = (1 / (2n)) * ||A x - b||_2^2
        grad f(x) = (1 / n) * A^T (A x - b)

    A is constructed (via QR decomposition) so that the eigenvalues of
    A^T A / n span [mu, L] with L = mu * kappa (log-spaced spectrum),
    giving a known condition number kappa = L / mu.

    By construction b = A @ x* with x* = 0, so f(x*) = 0 and the loss
    equals the suboptimality gap f(x) - f*.

    Accepts either (n, d) or the legacy keyword pair (n_samples, n_features).
    """

    def __init__(self, n: int = None, d: int = None, kappa: float = 10.0,
                 mu: float = 1.0, seed: int = 42,
                 n_samples: int = None, n_features: int = None):
        # Resolve legacy/new keyword arguments
        if n_samples is not None:
            n = n_samples
        if n_features is not None:
            d = n_features
        n = 200 if n is None else int(n)
        d = 50 if d is None else int(d)

        self.n_samples = n
        self.dim = d
        self.n_features = d  # backward-compat attribute
        self.kappa = float(kappa)
        self.mu = float(mu)
        self.L = self.mu * self.kappa
        self.seed = seed

        rng = np.random.default_rng(seed)

        # Orthonormal basis Q via QR decomposition
        M = rng.standard_normal((n, d))
        Q, _ = np.linalg.qr(M)  # shape (n, d), Q^T Q = I_d (when n >= d)

        # Log-spaced eigenvalues in [mu, L]; singular values scale as sqrt(n * eig)
        eigvals = np.geomspace(self.mu, self.L, num=d)
        sing_vals = np.sqrt(n * eigvals)

        V_raw = rng.standard_normal((d, d))
        V, _ = np.linalg.qr(V_raw)

        self.A = (Q * sing_vals) @ V.T
        self.x_star = np.zeros(d)  # f(x*) = 0 so f(x) == f(x) - f*
        self.b = self.A @ self.x_star

    def _resolve_batch(self, batch_indices, idx):
        # `idx` kept as a short alias used by some experiment scripts
        return batch_indices if idx is None else idx

    def loss(self, x: np.ndarray, batch_indices: np.ndarray = None, idx: np.ndarray = None) -> float:
        batch_indices = self._resolve_batch(batch_indices, idx)
        x = np.asarray(x, dtype=np.float64).flatten()
        if batch_indices is None:
            r = self.A @ x - self.b
            return 0.5 * float(np.dot(r, r)) / self.n_samples
        A_sub = self.A[batch_indices]
        b_sub = self.b[batch_indices]
        r = A_sub @ x - b_sub
        return 0.5 * float(np.dot(r, r)) / len(batch_indices)

    def grad(self, x: np.ndarray, batch_indices: np.ndarray = None, idx: np.ndarray = None) -> np.ndarray:
        batch_indices = self._resolve_batch(batch_indices, idx)
        x = np.asarray(x, dtype=np.float64).flatten()
        if batch_indices is None:
            r = self.A @ x - self.b
            return (self.A.T @ r) / self.n_samples
        A_sub = self.A[batch_indices]
        b_sub = self.b[batch_indices]
        r_sub = A_sub @ x - b_sub
        return (A_sub.T @ r_sub) / len(batch_indices)


# Backward-compatible alias (root codebase used this name).
QuadraticLeastSquares = LeastSquaresProblem
