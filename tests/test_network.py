"""End-to-end behavior of the MLP."""

import unittest

import numpy as np

from neural_network.data import load_splits, one_hot
from neural_network.network import MLP
from neural_network.optimizers import Adam


class NetworkTests(unittest.TestCase):
    def test_learns_xor(self):
        """XOR is not linearly separable, so this needs the hidden layer."""
        x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
        y = np.array([0, 1, 1, 0])
        model = MLP([2, 8, 2], activation="tanh", seed=0)
        model.fit(x, one_hot(y, 2), Adam(lr=0.05), epochs=500, batch_size=4)
        np.testing.assert_array_equal(model.predict(x), y)

    def test_training_reduces_loss(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(100, 5))
        y = one_hot((x[:, 0] + x[:, 1] > 0).astype(int), 2)
        model = MLP([5, 8, 2], seed=0)
        history = model.fit(x, y, Adam(lr=0.01), epochs=20, batch_size=16)
        self.assertLess(history["train_loss"][-1], history["train_loss"][0])

    def test_same_seed_gives_same_result(self):
        x = np.random.default_rng(1).normal(size=(20, 4))
        y = one_hot(np.arange(20) % 3, 3)
        losses = []
        for _ in range(2):
            model = MLP([4, 5, 3], seed=7)
            history = model.fit(x, y, Adam(lr=0.01), epochs=3, batch_size=8)
            losses.append(history["train_loss"])
        self.assertEqual(losses[0], losses[1])

    def test_predict_proba_rows_sum_to_one(self):
        model = MLP([4, 5, 3], seed=0)
        probs = model.predict_proba(np.ones((6, 4)))
        self.assertEqual(probs.shape, (6, 3))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0)

    def test_invalid_layer_sizes(self):
        with self.assertRaises(ValueError):
            MLP([10])

    def test_digits_accuracy_above_95_percent(self):
        splits = load_splits(seed=42)
        x_train, y_train = splits["train"]
        x_val, y_val = splits["val"]
        model = MLP([64, 64, 10], seed=42)
        model.fit(x_train, one_hot(y_train), Adam(lr=0.001), epochs=30, batch_size=32)
        self.assertGreater(np.mean(model.predict(x_val) == y_val), 0.95)


class DataTests(unittest.TestCase):
    def test_splits_are_disjoint_and_scaled(self):
        splits = load_splits(seed=42)
        sizes = [len(splits[name][1]) for name in ("train", "val", "test")]
        self.assertEqual(sum(sizes), 1797)
        for name in ("train", "val", "test"):
            x, _ = splits[name]
            self.assertGreaterEqual(x.min(), 0.0)
            self.assertLessEqual(x.max(), 1.0)
        rows = {tuple(r) for r in splits["train"][0]}
        overlap = sum(tuple(r) in rows for r in splits["test"][0])
        # The digits dataset contains a few exact duplicate images, so allow
        # a tiny overlap from duplicates while catching a broken split.
        self.assertLess(overlap, 10)


if __name__ == "__main__":
    unittest.main()
