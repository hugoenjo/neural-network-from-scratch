"""Run the full experiment on the digits dataset.

1. Compare optimizers (SGD, Momentum, Adam) with the same architecture.
2. Compare hidden-layer sizes and L2 strengths with the best optimizer.
3. Select the configuration with the best validation accuracy.
4. Evaluate it once on the held-out test set and save figures.

Usage:  PYTHONPATH=src python -m neural_network.train
"""

import json
import time
from pathlib import Path

import numpy as np

from .data import N_CLASSES, load_splits, one_hot
from .metrics import accuracy, confusion_matrix
from .network import MLP
from .optimizers import get_optimizer

SEED = 42
EPOCHS = 60
BATCH_SIZE = 32
RESULTS = Path("results")
FIGURES = RESULTS / "figures"

OPTIMIZER_SETTINGS = {
    "sgd": {"lr": 0.1},
    "momentum": {"lr": 0.05, "beta": 0.9},
    "adam": {"lr": 0.001},
}


def train_one(splits, hidden, optimizer, l2=0.0, activation="relu"):
    x_train, y_train = splits["train"]
    x_val, y_val = splits["val"]
    model = MLP([x_train.shape[1], *hidden, N_CLASSES], activation=activation, l2=l2, seed=SEED)
    opt = get_optimizer(optimizer, **OPTIMIZER_SETTINGS[optimizer])
    start = time.perf_counter()
    history = model.fit(
        x_train, one_hot(y_train), opt, epochs=EPOCHS, batch_size=BATCH_SIZE,
        x_val=x_val, y_val=one_hot(y_val),
    )
    seconds = time.perf_counter() - start
    return model, history, seconds


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    splits = load_splits(seed=SEED)
    sizes = {name: len(part[1]) for name, part in splits.items()}
    print(f"Split sizes: {sizes}")

    # 1. Optimizer comparison ------------------------------------------
    print("\n== Optimizer comparison (hidden=[64]) ==")
    optimizer_runs = {}
    for name in OPTIMIZER_SETTINGS:
        _, history, seconds = train_one(splits, [64], name)
        optimizer_runs[name] = history
        print(f"{name:9s} val_acc {history['val_acc'][-1]:.4f}  ({seconds:.1f}s)")

    # 2. Architecture / regularization search --------------------------
    print("\n== Architecture and L2 search (Adam) ==")
    candidates = []
    for hidden in ([32], [64], [128], [64, 32]):
        for l2 in (0.0, 1e-4, 1e-3):
            _, history, _ = train_one(splits, hidden, "adam", l2=l2)
            val_acc = history["val_acc"][-1]
            candidates.append({"hidden": hidden, "l2": l2, "optimizer": "adam", "val_acc": val_acc})
            print(f"hidden={str(hidden):9s} l2={l2:<7g} val_acc {val_acc:.4f}")
    for name, history in optimizer_runs.items():
        candidates.append({"hidden": [64], "l2": 0.0, "optimizer": name, "val_acc": history["val_acc"][-1]})

    # 3. Model selection on validation only ----------------------------
    # Ties are broken in favor of the smaller network.
    best = max(candidates, key=lambda c: (c["val_acc"], -sum(c["hidden"])))
    print(f"\nSelected: {best}")

    # 4. Final evaluation on the test set (used once) ------------------
    model, history, seconds = train_one(splits, best["hidden"], best["optimizer"], l2=best["l2"])
    x_test, y_test = splits["test"]
    y_pred = model.predict(x_test)
    test_acc = accuracy(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred, N_CLASSES)
    print(f"Test accuracy: {test_acc:.4f}  ({int((y_pred != y_test).sum())} errors of {len(y_test)})")

    # Baseline: a linear model, to show what the hidden layer adds.
    from sklearn.linear_model import LogisticRegression
    x_train, y_train = splits["train"]
    baseline = LogisticRegression(max_iter=2000).fit(x_train, y_train)
    baseline_acc = accuracy(y_test, baseline.predict(x_test))
    print(f"Baseline (logistic regression) test accuracy: {baseline_acc:.4f}")

    n_params = sum(p.size for p, _ in model.params_and_grads())
    metrics = {
        "split_sizes": sizes,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "optimizers_val_acc": {k: v["val_acc"][-1] for k, v in optimizer_runs.items()},
        "search": candidates,
        "selected": best,
        "parameters": int(n_params),
        "train_seconds": round(seconds, 2),
        "test_accuracy": test_acc,
        "test_errors": int((y_pred != y_test).sum()),
        "baseline_logistic_regression_test_accuracy": baseline_acc,
        "confusion_matrix": matrix.tolist(),
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    from .plots import plot_confusion_matrix, plot_misclassified, plot_optimizer_curves, plot_training_curves
    plot_optimizer_curves(optimizer_runs, FIGURES / "optimizer_comparison.png")
    plot_training_curves(history, FIGURES / "training_curves.png")
    plot_confusion_matrix(matrix, FIGURES / "confusion_matrix.png")
    plot_misclassified(x_test, y_test, y_pred, FIGURES / "misclassified.png")
    print(f"\nSaved metrics to {RESULTS / 'metrics.json'} and figures to {FIGURES}/")


if __name__ == "__main__":
    main()
