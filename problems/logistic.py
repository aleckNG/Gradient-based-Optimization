import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.optimize as opt


class LogisticRegressionProblem:
    """
    L2-regularized Logistic Regression problem (Tier 2).
    f(w) = (1/n) * sum_{i=1}^n log(1 + exp(-y_i * x_i^T w)) + (lambda / 2) * ||w||_2^2
    Labels y in {-1, +1}.
    Supports both dense NumPy arrays and SciPy sparse matrices (e.g. CSR).
    """

    def __init__(self, X, y, reg_lambda: float = 1e-3):
        self.n_samples, self.n_features = X.shape
        self.reg_lambda = float(reg_lambda)

        # Ensure y is vector of floats {-1.0, +1.0}
        self.y = np.asarray(y, dtype=np.float64).flatten()
        if not np.all(np.isin(self.y, [-1.0, 1.0])):
            # Automatically map 0/1 to -1/+1 if necessary
            self.y = np.where(self.y > 0, 1.0, -1.0)

        self.X = X
        self.is_sparse = sp.issparse(X)
        self._f_star = None
        self._w_star = None
        self._L = None
        self._mu = self.reg_lambda

    @property
    def mu(self) -> float:
        return self._mu

    @property
    def L(self) -> float:
        if self._L is None:
            self._compute_theoretical_constants()
        return self._L

    def _compute_theoretical_constants(self):
        """
        Compute theoretical constants:
        L = lambda_max(X^T X) / (4n) + lambda
        mu = lambda
        """
        if self.is_sparse:
            # For sparse matrix, largest singular value sigma_max^2 = lambda_max(X^T X)
            try:
                # svds finds largest singular value
                _, s, _ = spla.svds(self.X, k=1, which='LM')
                max_eigenval = float(s[0] ** 2)
            except Exception:
                # Fallback to power iteration
                max_eigenval = self._power_iteration_eigenval()
        else:
            if self.n_features <= 1000:
                gram = self.X.T @ self.X
                eigenvals = np.linalg.eigvalsh(gram)
                max_eigenval = float(eigenvals[-1])
            else:
                max_eigenval = self._power_iteration_eigenval()

        self._L = (max_eigenval / (4.0 * self.n_samples)) + self.reg_lambda

    def _power_iteration_eigenval(self, n_iter: int = 50) -> float:
        """Power iteration to estimate largest eigenvalue of X^T X."""
        rng = np.random.default_rng(42)
        v = rng.standard_normal(self.n_features)
        v /= np.linalg.norm(v)

        for _ in range(n_iter):
            # v = X^T (X v)
            if self.is_sparse:
                Xv = self.X.dot(v)
                v_next = self.X.T.dot(Xv)
            else:
                Xv = self.X @ v
                v_next = self.X.T @ Xv
            norm = np.linalg.norm(v_next)
            if norm == 0:
                return 1.0
            v = v_next / norm

        return float(norm)

    def loss(self, w: np.ndarray, batch_indices: np.ndarray = None) -> float:
        """
        Compute loss f(w). Uses np.logaddexp for numerical stability.
        """
        w = np.asarray(w, dtype=np.float64).flatten()
        if batch_indices is None:
            X_sub = self.X
            y_sub = self.y
            n_sub = self.n_samples
        else:
            X_sub = self.X[batch_indices]
            y_sub = self.y[batch_indices]
            n_sub = len(batch_indices)

        if self.is_sparse:
            z = X_sub.dot(w)
        else:
            z = X_sub @ w

        # margin = y * (X w)
        margins = y_sub * z
        # log(1 + exp(-margin)) = logaddexp(0, -margin)
        losses = np.logaddexp(0.0, -margins)
        data_loss = np.mean(losses)
        reg_loss = 0.5 * self.reg_lambda * np.sum(w ** 2)
        return float(data_loss + reg_loss)

    def grad(self, w: np.ndarray, batch_indices: np.ndarray = None) -> np.ndarray:
        """
        Compute gradient grad f(w).
        grad = (1/n) * X^T (-y / (1 + exp(y * (X w)))) + lambda * w
             = (1/n) * X^T (-y * sigmoid(-y * (X w))) + lambda * w
        """
        w = np.asarray(w, dtype=np.float64).flatten()
        if batch_indices is None:
            X_sub = self.X
            y_sub = self.y
            n_sub = self.n_samples
        else:
            X_sub = self.X[batch_indices]
            y_sub = self.y[batch_indices]
            n_sub = len(batch_indices)

        if self.is_sparse:
            z = X_sub.dot(w)
        else:
            z = X_sub @ w

        margins = y_sub * z
        # sigmoid(-margin) = 1 / (1 + exp(margin))
        # Stable sigmoid:
        # For margin >= 0: exp(-margin) / (1 + exp(-margin))
        # For margin < 0: 1 / (1 + exp(margin))
        probs = np.empty_like(margins)
        pos_mask = margins >= 0
        neg_mask = ~pos_mask
        probs[pos_mask] = np.exp(-margins[pos_mask]) / (1.0 + np.exp(-margins[pos_mask]))
        probs[neg_mask] = 1.0 / (1.0 + np.exp(margins[neg_mask]))

        # coeff = -y * probs / n_sub
        coeffs = -y_sub * probs / n_sub

        if self.is_sparse:
            grad_data = X_sub.T.dot(coeffs)
            if sp.issparse(grad_data):
                grad_data = grad_data.toarray().flatten()
            else:
                grad_data = grad_data.flatten()
        else:
            grad_data = X_sub.T @ coeffs

        grad_full = grad_data + self.reg_lambda * w
        return grad_full

    def compute_optimal_reference(self, maxiter: int = 5000, gtol: float = 1e-12, ftol: float = 1e-18):
        """
        Find highly accurate reference optimum f* using SciPy L-BFGS-B as specified in Section 8.2:
        gtol=1e-12, ftol=1e-18.
        """
        w0 = np.zeros(self.n_features, dtype=np.float64)

        def fun_and_grad(w):
            f_val = self.loss(w)
            g_val = self.grad(w)
            return f_val, g_val

        res = opt.minimize(
            fun=fun_and_grad,
            x0=w0,
            method='L-BFGS-B',
            jac=True,
            options={'maxiter': maxiter, 'gtol': gtol, 'ftol': ftol}
        )

        self._w_star = res.x
        self._f_star = float(res.fun)
        grad_norm = float(np.linalg.norm(self.grad(self._w_star)))

        return {
            'w_star': self._w_star,
            'f_star': self._f_star,
            'grad_norm': grad_norm,
            'success': res.success,
            'nit': res.nit
        }

    @property
    def f_star(self) -> float:
        if self._f_star is None:
            res = self.compute_optimal_reference()
            self._f_star = res['f_star']
        return self._f_star

