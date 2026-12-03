"""Loss functions.

Softmax and cross-entropy are combined because their joint gradient is very
simple and numerically stable: dL/dz = (softmax(z) - y) / batch_size.
"""

import numpy as np

from .activations import softmax

EPS = 1e-12


class SoftmaxCrossEntropy:
    """Multiclass cross-entropy on raw scores (logits) and one-hot targets."""

    def forward(self, logits, y_onehot):
        self.probs = softmax(logits)
        self.y = y_onehot
        return float(-np.mean(np.sum(y_onehot * np.log(self.probs + EPS), axis=1)))

    def backward(self):
        return (self.probs - self.y) / self.y.shape[0]


class MeanSquaredError:
    """MSE on raw outputs, averaged over all elements."""

    def forward(self, predictions, targets):
        self.diff = predictions - targets
        return float(np.mean(self.diff**2))

    def backward(self):
        return 2.0 * self.diff / self.diff.size
