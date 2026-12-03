"""Multilayer perceptron for classification, built from the pieces in this package."""

import numpy as np

from .activations import get_activation, softmax
from .layers import Dense
from .losses import SoftmaxCrossEntropy
from .metrics import accuracy


class MLP:
    """A feed-forward network: Dense -> activation -> ... -> Dense -> softmax.

    Parameters
    ----------
    layer_sizes : list of int
        For example ``[64, 32, 10]`` builds 64 inputs, one hidden layer of 32
        units and 10 output classes.
    activation : "relu", "tanh" or "sigmoid"
        Activation used in every hidden layer.
    l2 : float
        L2 weight-decay strength. Adds ``l2 / 2 * sum(W**2)`` to the loss
        (biases are not regularized).
    seed : int or None
        Seed for weight initialization and mini-batch shuffling.
    """

    def __init__(self, layer_sizes, activation="relu", l2=0.0, seed=None):
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes needs at least an input and an output size")
        self.rng = np.random.default_rng(seed)
        init = "he" if activation == "relu" else "xavier"
        self.layers = []
        for i, (n_in, n_out) in enumerate(zip(layer_sizes[:-1], layer_sizes[1:])):
            self.layers.append(Dense(n_in, n_out, init=init, rng=self.rng))
            if i < len(layer_sizes) - 2:  # no activation after the output layer
                self.layers.append(get_activation(activation))
        self.loss_fn = SoftmaxCrossEntropy()
        self.l2 = l2

    # ----- core passes -------------------------------------------------
    def forward(self, x):
        """Return raw scores (logits) of shape (batch, n_classes)."""
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        if self.l2:
            for layer in self.dense_layers:
                layer.dW += self.l2 * layer.W

    @property
    def dense_layers(self):
        return [layer for layer in self.layers if isinstance(layer, Dense)]

    def params_and_grads(self):
        pairs = []
        for layer in self.dense_layers:
            pairs.extend(layer.params_and_grads())
        return pairs

    def loss(self, x, y_onehot):
        """Data loss plus L2 penalty. Also prepares gradients for ``backward``."""
        data_loss = self.loss_fn.forward(self.forward(x), y_onehot)
        penalty = 0.5 * self.l2 * sum(np.sum(layer.W**2) for layer in self.dense_layers)
        return data_loss + penalty

    # ----- prediction --------------------------------------------------
    def predict_proba(self, x):
        return softmax(self.forward(x))

    def predict(self, x):
        return np.argmax(self.forward(x), axis=1)

    # ----- training ----------------------------------------------------
    def fit(self, x, y_onehot, optimizer, epochs=50, batch_size=32, x_val=None, y_val=None, verbose=False):
        """Mini-batch training. Returns a history dict of per-epoch metrics."""
        history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        n = x.shape[0]
        for epoch in range(1, epochs + 1):
            order = self.rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                self.loss(x[idx], y_onehot[idx])
                self.backward(self.loss_fn.backward())
                optimizer.step(self.params_and_grads())

            history["train_loss"].append(self.loss(x, y_onehot))
            history["train_acc"].append(accuracy(y_onehot.argmax(axis=1), self.predict(x)))
            if x_val is not None:
                history["val_loss"].append(self.loss(x_val, y_val))
                history["val_acc"].append(accuracy(y_val.argmax(axis=1), self.predict(x_val)))
            if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == epochs):
                msg = f"epoch {epoch:3d}  loss {history['train_loss'][-1]:.4f}  acc {history['train_acc'][-1]:.3f}"
                if x_val is not None:
                    msg += f"  val_loss {history['val_loss'][-1]:.4f}  val_acc {history['val_acc'][-1]:.3f}"
                print(msg)
        return history
