"""Backpropagation is checked against numerical finite differences."""

import unittest

import numpy as np

from neural_network.data import one_hot
from neural_network.gradient_check import check_gradients
from neural_network.network import MLP


class GradientCheckTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.x = rng.normal(size=(6, 5))
        self.y = one_hot(rng.integers(0, 3, size=6), n_classes=3)

    def assert_gradients_match(self, model):
        error = check_gradients(model, self.x, self.y)
        self.assertLess(error, 1e-6, f"relative gradient error {error:.2e}")

    def test_tanh_network(self):
        self.assert_gradients_match(MLP([5, 4, 3], activation="tanh", seed=1))

    def test_sigmoid_network(self):
        self.assert_gradients_match(MLP([5, 4, 3], activation="sigmoid", seed=1))

    def test_relu_network_two_hidden_layers(self):
        self.assert_gradients_match(MLP([5, 6, 4, 3], activation="relu", seed=1))

    def test_l2_regularization_gradient(self):
        self.assert_gradients_match(MLP([5, 4, 3], activation="tanh", l2=0.1, seed=1))


if __name__ == "__main__":
    unittest.main()
