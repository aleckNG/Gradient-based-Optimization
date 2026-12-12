import numpy as np
from problems.quadratic import LeastSquaresProblem
from problems.classic2d import Quadratic2D, Rosenbrock2D, Beale2D

def central_diff_grad(problem, x: np.ndarray, h: float = 1e-5) -> np.ndarray:
    grad_num = np.zeros_like(x, dtype=np.float64)
    for i in range(len(x)):
        e_i = np.zeros_like(x, dtype=np.float64)
        e_i[i] = 1.0
        grad_num[i] = (problem.loss(x + h * e_i) - problem.loss(x - h * e_i)) / (2.0 * h)
    return grad_num

def check_problem(problem, dim: int, seed: int = 123):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(dim)
    g_ana = problem.grad(x)
    g_num = central_diff_grad(problem, x, h=1e-5)
    rel_err = np.linalg.norm(g_ana - g_num) / max(1e-12, np.linalg.norm(g_ana) + np.linalg.norm(g_num))
    assert rel_err < 1e-6, f"Gradcheck failed for {problem.__class__.__name__}: rel_err={rel_err}"

def test_all_tier1_gradients():
    check_problem(LeastSquaresProblem(n=100, d=50, kappa=25.0), dim=50)
    check_problem(Quadratic2D(mu=1.0, L=20.0), dim=2)
    check_problem(Rosenbrock2D(), dim=2)
    check_problem(Beale2D(), dim=2)