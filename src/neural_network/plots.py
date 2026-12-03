"""Figures for the README. Uses a non-interactive backend so it runs anywhere."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"sgd": "#4C72B0", "momentum": "#DD8452", "adam": "#55A868"}


def plot_optimizer_curves(runs, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, history in runs.items():
        epochs = range(1, len(history["train_loss"]) + 1)
        axes[0].plot(epochs, history["train_loss"], label=name, color=COLORS.get(name))
        axes[1].plot(epochs, history["val_acc"], label=name, color=COLORS.get(name))
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Cross-entropy", yscale="log")
    axes[1].set(title="Validation accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0.85, 1.0))
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_training_curves(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy", yscale="log")
    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"], label="validation")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0.85, 1.0))
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion_matrix(matrix, path):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(matrix, cmap="Blues")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if value:
                color = "white" if value > matrix.max() / 2 else "black"
                ax.text(j, i, value, ha="center", va="center", color=color, fontsize=9)
    ax.set(title="Confusion matrix (test set)", xlabel="Predicted digit", ylabel="True digit",
           xticks=range(10), yticks=range(10))
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_misclassified(x, y_true, y_pred, path, limit=10):
    wrong = np.flatnonzero(y_true != y_pred)[:limit]
    if len(wrong) == 0:
        return
    fig, axes = plt.subplots(1, len(wrong), figsize=(1.4 * len(wrong), 1.9))
    axes = np.atleast_1d(axes)
    for ax, i in zip(axes, wrong):
        ax.imshow(x[i].reshape(8, 8), cmap="gray_r")
        ax.set_title(f"true {y_true[i]}\npred {y_pred[i]}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
