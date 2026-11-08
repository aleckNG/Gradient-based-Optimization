import numpy as np
import pytest
import torch

from optim.adaptive import AdaGrad, RMSProp, Adam, AMSGrad, AdamW


@pytest.fixture
def test_setup():
    rng = np.random.default_rng(42)
    dim = 10
    n_steps = 50
    x0 = rng.standard_normal(dim)
    grads = rng.standard_normal((n_steps, dim))
    return x0, grads


def test_adagrad_matches_torch(test_setup):
    x0, grads = test_setup
    lr = 0.05
    eps = 1e-10

    # Custom AdaGrad
    opt_mine = AdaGrad(lr=lr, eps=eps)
    x_mine = x0.copy()
    for g in grads:
        x_mine = opt_mine.step(x_mine, g)

    # PyTorch Adagrad
    x_torch = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
    opt_torch = torch.optim.Adagrad([x_torch], lr=lr, eps=eps)
    for g in grads:
        opt_torch.zero_grad()
        x_torch.grad = torch.tensor(g, dtype=torch.float64)
        opt_torch.step()

    diff = np.max(np.abs(x_mine - x_torch.detach().numpy()))
    assert diff < 1e-6, f"AdaGrad diff {diff} exceeds tolerance 1e-6"


def test_rmsprop_matches_torch(test_setup):
    x0, grads = test_setup
    lr = 0.01
    rho = 0.9
    eps = 1e-8

    # Custom RMSProp
    opt_mine = RMSProp(lr=lr, rho=rho, eps=eps)
    x_mine = x0.copy()
    for g in grads:
        x_mine = opt_mine.step(x_mine, g)

    # PyTorch RMSprop (alpha corresponds to rho in literature)
    x_torch = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
    opt_torch = torch.optim.RMSprop([x_torch], lr=lr, alpha=rho, eps=eps, momentum=0.0, centered=False)
    for g in grads:
        opt_torch.zero_grad()
        x_torch.grad = torch.tensor(g, dtype=torch.float64)
        opt_torch.step()

    diff = np.max(np.abs(x_mine - x_torch.detach().numpy()))
    assert diff < 1e-6, f"RMSProp diff {diff} exceeds tolerance 1e-6"


def test_adam_matches_torch(test_setup):
    x0, grads = test_setup
    lr = 0.01
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8

    # Custom Adam
    opt_mine = Adam(lr=lr, beta1=beta1, beta2=beta2, eps=eps, bias_correction=True)
    x_mine = x0.copy()
    for g in grads:
        x_mine = opt_mine.step(x_mine, g)

    # PyTorch Adam
    x_torch = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
    opt_torch = torch.optim.Adam([x_torch], lr=lr, betas=(beta1, beta2), eps=eps)
    for g in grads:
        opt_torch.zero_grad()
        x_torch.grad = torch.tensor(g, dtype=torch.float64)
        opt_torch.step()

    diff = np.max(np.abs(x_mine - x_torch.detach().numpy()))
    assert diff < 1e-6, f"Adam diff {diff} exceeds tolerance 1e-6"


def test_amsgrad_matches_torch(test_setup):
    x0, grads = test_setup
    lr = 0.01
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8

    # Custom AMSGrad
    opt_mine = AMSGrad(lr=lr, beta1=beta1, beta2=beta2, eps=eps, bias_correction=True)
    x_mine = x0.copy()
    for g in grads:
        x_mine = opt_mine.step(x_mine, g)

    # PyTorch Adam with amsgrad=True
    x_torch = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
    opt_torch = torch.optim.Adam([x_torch], lr=lr, betas=(beta1, beta2), eps=eps, amsgrad=True)
    for g in grads:
        opt_torch.zero_grad()
        x_torch.grad = torch.tensor(g, dtype=torch.float64)
        opt_torch.step()

    diff = np.max(np.abs(x_mine - x_torch.detach().numpy()))
    assert diff < 1e-6, f"AMSGrad diff {diff} exceeds tolerance 1e-6"


def test_adamw_matches_torch(test_setup):
    x0, grads = test_setup
    lr = 0.01
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    weight_decay = 0.05

    # Custom AdamW
    opt_mine = AdamW(lr=lr, beta1=beta1, beta2=beta2, eps=eps, weight_decay=weight_decay)
    x_mine = x0.copy()
    for g in grads:
        x_mine = opt_mine.step(x_mine, g)

    # PyTorch AdamW
    x_torch = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
    opt_torch = torch.optim.AdamW([x_torch], lr=lr, betas=(beta1, beta2), eps=eps, weight_decay=weight_decay)
    for g in grads:
        opt_torch.zero_grad()
        x_torch.grad = torch.tensor(g, dtype=torch.float64)
        opt_torch.step()

    diff = np.max(np.abs(x_mine - x_torch.detach().numpy()))
    assert diff < 1e-6, f"AdamW diff {diff} exceeds tolerance 1e-6"

