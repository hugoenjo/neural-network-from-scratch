"""Fully connected (dense) layer."""

import numpy as np


class Dense:
    """Affine layer: z = x @ W + b.

    Shapes: x is (batch, n_in), W is (n_in, n_out), b is (n_out,).
    """

    def __init__(self, n_in, n_out, init="he", rng=None):
        rng = np.random.default_rng() if rng is None else rng
        if init == "he":  # suited to ReLU
            scale = np.sqrt(2.0 / n_in)
        elif init == "xavier":  # suited to tanh / sigmoid
            scale = np.sqrt(1.0 / n_in)
        else:
            raise ValueError(f"Unknown init {init!r}")
        self.W = rng.normal(0.0, scale, size=(n_in, n_out))
        self.b = np.zeros(n_out)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, grad_output):
        """Given dL/dz, store dL/dW and dL/db and return dL/dx."""
        self.dW = self.x.T @ grad_output
        self.db = grad_output.sum(axis=0)
        return grad_output @ self.W.T

    def params_and_grads(self):
        return [(self.W, self.dW), (self.b, self.db)]
