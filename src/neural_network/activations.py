"""Activation functions and their derivatives.

Each activation is a small class with ``forward`` and ``backward``. ``forward``
caches whatever ``backward`` needs, so the gradient can be computed with the
chain rule: dL/dz = dL/da * da/dz.
"""

import numpy as np


class ReLU:
    """Rectified linear unit: a = max(0, z)."""

    def forward(self, z):
        self.z = z
        return np.maximum(0.0, z)

    def backward(self, grad_output):
        return grad_output * (self.z > 0)


class Sigmoid:
    """Logistic sigmoid: a = 1 / (1 + exp(-z))."""

    def forward(self, z):
        # Clipping avoids overflow warnings in exp for very negative inputs.
        self.a = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
        return self.a

    def backward(self, grad_output):
        return grad_output * self.a * (1.0 - self.a)


class Tanh:
    """Hyperbolic tangent."""

    def forward(self, z):
        self.a = np.tanh(z)
        return self.a

    def backward(self, grad_output):
        return grad_output * (1.0 - self.a**2)


def softmax(z):
    """Row-wise softmax, shifted by the row max for numerical stability."""
    shifted = z - z.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


ACTIVATIONS = {"relu": ReLU, "sigmoid": Sigmoid, "tanh": Tanh}


def get_activation(name):
    try:
        return ACTIVATIONS[name]()
    except KeyError:
        raise ValueError(f"Unknown activation {name!r}; choose from {sorted(ACTIVATIONS)}") from None
