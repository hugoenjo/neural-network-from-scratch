"""Data loading and preprocessing.

Uses scikit-learn's bundled *digits* dataset: 1,797 handwritten digits as
8x8 grayscale images (pixel values 0-16). It ships with scikit-learn, so no
download is needed. scikit-learn is used only to load and split the data.
"""

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

N_CLASSES = 10


def one_hot(labels, n_classes=N_CLASSES):
    out = np.zeros((len(labels), n_classes))
    out[np.arange(len(labels)), labels] = 1.0
    return out


def load_splits(seed=42, val_size=0.2, test_size=0.2):
    """Return stratified train / validation / test splits.

    Pixels are scaled to [0, 1] by dividing by 16 (the known maximum), so no
    statistics are learned from validation or test data.
    """
    digits = load_digits()
    x = digits.data / 16.0
    y = digits.target

    x_dev, x_test, y_dev, y_test = train_test_split(
        x, y, test_size=test_size, stratify=y, random_state=seed
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_dev, y_dev, test_size=val_size / (1 - test_size), stratify=y_dev, random_state=seed
    )
    return {
        "train": (x_train, y_train),
        "val": (x_val, y_val),
        "test": (x_test, y_test),
    }
