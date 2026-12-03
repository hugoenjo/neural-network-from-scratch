"""Numerical gradient checking.

Backpropagation is easy to get subtly wrong. This module compares the analytic
gradients from ``MLP.backward`` with central finite differences:

    dL/dp  ~  (L(p + h) - L(p - h)) / (2h)
"""

import numpy as np


def relative_error(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b))))


def check_gradients(model, x, y_onehot, h=1e-5):
    """Return the worst relative error between analytic and numerical gradients."""
    model.loss(x, y_onehot)
    model.backward(model.loss_fn.backward())
    analytic = [grad.copy() for _, grad in model.params_and_grads()]

    worst = 0.0
    for (param, _), grad in zip(model.params_and_grads(), analytic):
        numeric = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            original = param[i]
            param[i] = original + h
            loss_plus = model.loss(x, y_onehot)
            param[i] = original - h
            loss_minus = model.loss(x, y_onehot)
            param[i] = original
            numeric[i] = (loss_plus - loss_minus) / (2 * h)
        worst = max(worst, relative_error(grad, numeric))
    return worst
