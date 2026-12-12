import numpy as np
import torch
from optim.first_order import GD, SGD, Momentum, Nesterov

def run_mine(opt, x0, grads):
    opt.reset()
    x = x0.copy()
    for g in grads:
        x = opt.step(x, g)
    return x

def run_torch(torch_opt_cls, lr, x0, grads, **kwargs):
    x_tensor = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
    opt = torch_opt_cls([x_tensor], lr=lr, **kwargs)
    for g in grads:
        opt.zero_grad()
        x_tensor.grad = torch.tensor(g, dtype=torch.float64)
        opt.step()
    return x_tensor.detach().numpy()

def test_part_d_matches_pytorch():
    rng = np.random.default_rng(42)
    x0 = rng.standard_normal(10)
    grads = rng.standard_normal((50, 10))
    lr = 0.05

    # 1. Check GD / SGD
    x_gd = run_mine(GD(lr=lr), x0, grads)
    x_sgd = run_mine(SGD(lr=lr), x0, grads)
    x_torch_sgd = run_torch(torch.optim.SGD, lr, x0, grads)
    assert np.allclose(x_gd, x_torch_sgd, atol=1e-6), "GD mismatch!"
    assert np.allclose(x_sgd, x_torch_sgd, atol=1e-6), "SGD mismatch!"

    # 2. Check Momentum
    x_mom = run_mine(Momentum(lr=lr, beta=0.9), x0, grads)
    x_torch_mom = run_torch(torch.optim.SGD, lr, x0, grads, momentum=0.9)
    assert np.allclose(x_mom, x_torch_mom, atol=1e-6), "Momentum mismatch!"

    # 3. Check Nesterov (PyTorch form)
    x_nag = run_mine(Nesterov(lr=lr, beta=0.9, form="pytorch"), x0, grads)
    x_torch_nag = run_torch(torch.optim.SGD, lr, x0, grads, momentum=0.9, nesterov=True)
    assert np.allclose(x_nag, x_torch_nag, atol=1e-6), "Nesterov mismatch!"

if __name__ == "__main__":
    test_part_d_matches_pytorch()
    print("ALL PART D OPTIMIZERS MATCH PYTORCH WITHIN 1e-6!")