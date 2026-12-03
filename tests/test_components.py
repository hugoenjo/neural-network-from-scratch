"""Unit tests for activations, losses, layers, optimizers and metrics."""

import unittest

import numpy as np

from neural_network.activations import ReLU, Sigmoid, Tanh, get_activation, softmax
from neural_network.data import one_hot
from neural_network.layers import Dense
from neural_network.losses import MeanSquaredError, SoftmaxCrossEntropy
from neural_network.metrics import accuracy, confusion_matrix
from neural_network.optimizers import SGD, Adam, Momentum, get_optimizer


class ActivationTests(unittest.TestCase):
    def test_relu_forward_and_backward(self):
        relu = ReLU()
        np.testing.assert_array_equal(relu.forward(np.array([[-2.0, 0.0, 3.0]])), [[0.0, 0.0, 3.0]])
        np.testing.assert_array_equal(relu.backward(np.ones((1, 3))), [[0.0, 0.0, 1.0]])

    def test_sigmoid_is_stable_for_large_inputs(self):
        out = Sigmoid().forward(np.array([-1000.0, 0.0, 1000.0]))
        self.assertTrue(np.all(np.isfinite(out)))
        np.testing.assert_allclose(out, [0.0, 0.5, 1.0], atol=1e-12)

    def test_tanh_derivative_at_zero_is_one(self):
        tanh = Tanh()
        tanh.forward(np.zeros((1, 1)))
        self.assertAlmostEqual(tanh.backward(np.ones((1, 1)))[0, 0], 1.0)

    def test_softmax_rows_sum_to_one_and_handle_large_values(self):
        probs = softmax(np.array([[1000.0, 1001.0, 1002.0], [0.0, 0.0, 0.0]]))
        self.assertTrue(np.all(np.isfinite(probs)))
        np.testing.assert_allclose(probs.sum(axis=1), [1.0, 1.0])
        np.testing.assert_allclose(probs[1], [1 / 3] * 3)

    def test_unknown_activation_raises(self):
        with self.assertRaises(ValueError):
            get_activation("swish")


class LossTests(unittest.TestCase):
    def test_cross_entropy_of_uniform_prediction_is_log_k(self):
        loss = SoftmaxCrossEntropy().forward(np.zeros((4, 10)), one_hot(np.arange(4)))
        self.assertAlmostEqual(loss, np.log(10))

    def test_cross_entropy_gradient_is_probs_minus_targets(self):
        loss_fn = SoftmaxCrossEntropy()
        logits = np.array([[2.0, 1.0, 0.1]])
        y = np.array([[0.0, 1.0, 0.0]])
        loss_fn.forward(logits, y)
        np.testing.assert_allclose(loss_fn.backward(), softmax(logits) - y)

    def test_mse(self):
        mse = MeanSquaredError()
        self.assertAlmostEqual(mse.forward(np.array([[1.0, 3.0]]), np.array([[0.0, 1.0]])), 2.5)
        np.testing.assert_allclose(mse.backward(), [[1.0, 2.0]])


class DenseTests(unittest.TestCase):
    def test_shapes(self):
        layer = Dense(4, 3, rng=np.random.default_rng(0))
        out = layer.forward(np.ones((5, 4)))
        self.assertEqual(out.shape, (5, 3))
        grad_in = layer.backward(np.ones((5, 3)))
        self.assertEqual(grad_in.shape, (5, 4))
        self.assertEqual(layer.dW.shape, (4, 3))
        self.assertEqual(layer.db.shape, (3,))

    def test_he_initialization_scale(self):
        layer = Dense(1000, 500, init="he", rng=np.random.default_rng(0))
        self.assertAlmostEqual(layer.W.std(), np.sqrt(2 / 1000), delta=0.002)
        np.testing.assert_array_equal(layer.b, 0.0)

    def test_unknown_init_raises(self):
        with self.assertRaises(ValueError):
            Dense(2, 2, init="zeros")


class OptimizerTests(unittest.TestCase):
    """Every optimizer should minimize the convex function f(p) = sum(p**2)."""

    def minimize(self, optimizer, steps=500):
        p = np.array([3.0, -2.0])
        for _ in range(steps):
            optimizer.step([(p, 2 * p)])
        return p

    def test_sgd_single_step(self):
        p = np.array([1.0])
        SGD(lr=0.1).step([(p, np.array([2.0]))])
        np.testing.assert_allclose(p, [0.8])

    def test_all_optimizers_converge(self):
        for optimizer in (SGD(lr=0.1), Momentum(lr=0.05), Adam(lr=0.05)):
            with self.subTest(optimizer=type(optimizer).__name__):
                np.testing.assert_allclose(self.minimize(optimizer), [0.0, 0.0], atol=1e-3)

    def test_unknown_optimizer_raises(self):
        with self.assertRaises(ValueError):
            get_optimizer("rmsprop")


class MetricTests(unittest.TestCase):
    def test_accuracy(self):
        self.assertEqual(accuracy([0, 1, 2, 3], [0, 1, 0, 3]), 0.75)

    def test_confusion_matrix(self):
        matrix = confusion_matrix([0, 0, 1, 2], [0, 1, 1, 2], n_classes=3)
        np.testing.assert_array_equal(matrix, [[1, 1, 0], [0, 1, 0], [0, 0, 1]])

    def test_one_hot(self):
        np.testing.assert_array_equal(one_hot(np.array([2, 0]), 3), [[0, 0, 1], [1, 0, 0]])


if __name__ == "__main__":
    unittest.main()
