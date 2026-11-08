import numpy as np
import scipy.sparse as sp
import pytest

from problems.logistic import LogisticRegressionProblem


def test_logistic_gradient_finite_difference():
    """
    Check analytical gradient of L2-regularized logistic regression against
    central finite differences:
    (f(x + h*e_i) - f(x - h*e_i)) / (2*h) with h = 1e-5.
    Relative error must be < 1e-6.
    """
    rng = np.random.default_rng(42)
    n_samples = 100
    n_features = 15
    reg_lambda = 0.05

    # Dense data test
    X_dense = rng.standard_normal((n_samples, n_features))
    y = rng.choice([-1.0, 1.0], size=n_samples)
    problem_dense = LogisticRegressionProblem(X_dense, y, reg_lambda=reg_lambda)

    w = rng.standard_normal(n_features)
    analytical_grad = problem_dense.grad(w)

    h = 1e-5
    num_grad = np.zeros_like(w)
    for i in range(n_features):
        w_plus = w.copy()
        w_plus[i] += h
        w_minus = w.copy()
        w_minus[i] -= h
        num_grad[i] = (problem_dense.loss(w_plus) - problem_dense.loss(w_minus)) / (2.0 * h)

    abs_diff = np.abs(analytical_grad - num_grad)
    denom = np.maximum(np.abs(analytical_grad) + np.abs(num_grad), 1e-8)
    rel_error = np.max(abs_diff / denom)

    assert rel_error < 1e-6, f"Dense relative error {rel_error} exceeds 1e-6"

    # Sparse data test
    X_sparse = sp.random(n_samples, n_features, density=0.2, random_state=rng, format='csr')
    problem_sparse = LogisticRegressionProblem(X_sparse, y, reg_lambda=reg_lambda)

    analytical_grad_sp = problem_sparse.grad(w)
    num_grad_sp = np.zeros_like(w)
    for i in range(n_features):
        w_plus = w.copy()
        w_plus[i] += h
        w_minus = w.copy()
        w_minus[i] -= h
        num_grad_sp[i] = (problem_sparse.loss(w_plus) - problem_sparse.loss(w_minus)) / (2.0 * h)

    abs_diff_sp = np.abs(analytical_grad_sp - num_grad_sp)
    denom_sp = np.maximum(np.abs(analytical_grad_sp) + np.abs(num_grad_sp), 1e-8)
    rel_error_sp = np.max(abs_diff_sp / denom_sp)

    assert rel_error_sp < 1e-6, f"Sparse relative error {rel_error_sp} exceeds 1e-6"

