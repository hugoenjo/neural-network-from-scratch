"""Gradient-based optimizers. Each updates parameter arrays in place."""

import numpy as np


class SGD:
    """Plain stochastic gradient descent: p <- p - lr * g."""

    def __init__(self, lr=0.1):
        self.lr = lr

    def step(self, params_and_grads):
        for param, grad in params_and_grads:
            param -= self.lr * grad


class Momentum:
    """SGD with momentum: v <- beta * v - lr * g;  p <- p + v."""

    def __init__(self, lr=0.1, beta=0.9):
        self.lr = lr
        self.beta = beta
        self.velocity = {}

    def step(self, params_and_grads):
        for param, grad in params_and_grads:
            v = self.velocity.setdefault(id(param), np.zeros_like(param))
            v *= self.beta
            v -= self.lr * grad
            param += v


class Adam:
    """Adam (Kingma & Ba, 2015) with bias-corrected moment estimates."""

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {}
        self.v = {}

    def step(self, params_and_grads):
        self.t += 1
        for param, grad in params_and_grads:
            key = id(param)
            m = self.m.setdefault(key, np.zeros_like(param))
            v = self.v.setdefault(key, np.zeros_like(param))
            m *= self.beta1
            m += (1 - self.beta1) * grad
            v *= self.beta2
            v += (1 - self.beta2) * grad**2
            m_hat = m / (1 - self.beta1**self.t)
            v_hat = v / (1 - self.beta2**self.t)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


OPTIMIZERS = {"sgd": SGD, "momentum": Momentum, "adam": Adam}


def get_optimizer(name, **kwargs):
    try:
        return OPTIMIZERS[name](**kwargs)
    except KeyError:
        raise ValueError(f"Unknown optimizer {name!r}; choose from {sorted(OPTIMIZERS)}") from None
